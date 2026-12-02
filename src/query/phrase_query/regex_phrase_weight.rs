use std::sync::Arc;

use common::BitSet;
use tantivy_fst::{Automaton, Regex};

use super::PhraseScorer;
use crate::fieldnorm::FieldNormReader;
use crate::index::SegmentReader;
use crate::postings::{LoadedPostings, Postings, SegmentPostings, TermInfo};
use crate::query::bm25::Bm25Weight;
use crate::query::explanation::does_not_match;
use crate::query::union::{BitSetPostingUnion, SimpleUnion};
use crate::query::{BitSetDocSet, EmptyScorer, Explanation, Scorer, Weight};
use crate::schema::{Field, IndexRecordOption};
use crate::termdict::TermDictionary;
use crate::{DocId, DocSet, InvertedIndexReader, Score};

type UnionType = SimpleUnion<Box<dyn Postings + 'static>>;

// A short union can seek its cursors directly. Bound this linear scan so broad
// regexes retain the bitset buckets and their sparse-postings memory guard.
const STREAMING_UNION_MAX_TERMS: usize = 4;
const DOMINANT_STREAMING_UNION_MAX_TERMS: usize = 8;

/// Split only a bounded, skewed union. The largest cursor then estimates at
/// least half the union's size, rather than underestimating a balanced union.
fn dominant_streaming_term(term_infos: &[TermInfo]) -> Option<usize> {
    if term_infos.len() <= STREAMING_UNION_MAX_TERMS
        || term_infos.len() > DOMINANT_STREAMING_UNION_MAX_TERMS
    {
        return None;
    }
    let summed_doc_freq: u64 = term_infos.iter().map(|info| u64::from(info.doc_freq)).sum();
    term_infos
        .iter()
        .enumerate()
        .max_by_key(|(_, info)| info.doc_freq)
        .filter(|(_, info)| u64::from(info.doc_freq) * 2 >= summed_doc_freq)
        .map(|(at, _)| at)
}

/// The `RegexPhraseWeight` is the weight associated to a regex phrase query.
/// See RegexPhraseWeight::get_union_from_term_infos for some design decisions.
pub struct RegexPhraseWeight<A = Regex> {
    field: Field,
    phrase_terms: Vec<(usize, Arc<A>)>,
    similarity_weight_opt: Option<Bm25Weight>,
    slop: u32,
    max_expansions: u32,
}

impl<A> RegexPhraseWeight<A>
where
    A: Automaton + Send + Sync + 'static,
    A::State: Clone,
{
    /// Creates a new phrase weight.
    /// If `similarity_weight_opt` is None, then scoring is disabled
    pub fn new(
        field: Field,
        phrase_terms: Vec<(usize, Arc<A>)>,
        similarity_weight_opt: Option<Bm25Weight>,
        max_expansions: u32,
        slop: u32,
    ) -> RegexPhraseWeight<A> {
        RegexPhraseWeight {
            field,
            phrase_terms,
            similarity_weight_opt,
            slop,
            max_expansions,
        }
    }

    fn fieldnorm_reader(&self, reader: &SegmentReader) -> crate::Result<FieldNormReader> {
        if self.similarity_weight_opt.is_some() {
            if let Some(fieldnorm_reader) = reader.fieldnorms_readers().get_field(self.field)? {
                return Ok(fieldnorm_reader);
            }
        }
        Ok(FieldNormReader::constant(reader.max_doc(), 1))
    }

    pub(crate) fn phrase_scorer(
        &self,
        reader: &SegmentReader,
        boost: Score,
    ) -> crate::Result<Option<PhraseScorer<UnionType>>> {
        let similarity_weight_opt = self
            .similarity_weight_opt
            .as_ref()
            .map(|similarity_weight| similarity_weight.boost_by(boost));
        let fieldnorm_reader = self.fieldnorm_reader(reader)?;
        let mut posting_lists = Vec::new();
        let inverted_index = reader.inverted_index(self.field)?;
        let mut num_terms = 0;
        for &(offset, ref automaton) in &self.phrase_terms {
            let term_infos = match_term_infos_within_budget(
                inverted_index.terms(),
                automaton.as_ref(),
                &mut num_terms,
                self.max_expansions,
            )?;
            // If term_infos is empty, the phrase can not match any documents.
            if term_infos.is_empty() {
                return Ok(None);
            }
            let union = Self::get_union_from_term_infos(&term_infos, reader, &inverted_index)?;

            posting_lists.push((offset, union));
        }

        Ok(Some(PhraseScorer::new(
            posting_lists,
            similarity_weight_opt,
            fieldnorm_reader,
            self.slop,
        )))
    }

    /// Add all docs of the term to the docset
    fn add_to_bitset(
        inverted_index: &InvertedIndexReader,
        term_info: &TermInfo,
        doc_bitset: &mut BitSet,
    ) -> crate::Result<()> {
        let mut block_segment_postings = inverted_index
            .read_block_postings_from_terminfo(term_info, IndexRecordOption::Basic)?;
        loop {
            let docs = block_segment_postings.docs();
            if docs.is_empty() {
                break;
            }
            for &doc in docs {
                doc_bitset.insert(doc);
            }
            block_segment_postings.advance();
        }
        Ok(())
    }

    /// This function generates a union of document sets from multiple term information
    /// (`TermInfo`).
    ///
    /// It uses bucketing based on term frequency to optimize query performance and memory usage.
    /// The terms are divided into buckets based on their document frequency (the number of
    /// documents they appear in).
    ///
    /// ### Bucketing Strategy:
    /// Once a bucket contains more than 512 terms, it is moved to the end of the list and replaced
    /// with a new empty bucket.
    ///
    /// - **Sparse Term Buckets**: Terms with document frequency `< 100`.
    ///
    ///   Each sparse bucket contains:
    ///   - A `BitSet` to efficiently track which document IDs are present in the bucket, which is
    ///     used to drive the `DocSet`.
    ///   - A `Vec<LoadedPostings>` to store the postings for each term in that bucket.
    ///
    /// - **Other Term Buckets**:
    ///   - **Bucket 0**: Terms appearing in less than `0.1%` of documents.
    ///   - **Bucket 1**: Terms appearing in `0.1%` to `1%` of documents.
    ///   - **Bucket 2**: Terms appearing in `1%` to `10%` of documents.
    ///   - **Bucket 3**: Terms appearing in more than `10%` of documents.
    ///
    ///   Each bucket contains:
    ///   - A `BitSet` to efficiently track which document IDs are present in the bucket.
    ///   - A `Vec<SegmentPostings>` to store the postings for each term in that bucket.
    ///
    /// ### Design Choices:
    /// The main cost for a _unbucketed_ regex phrase query with a medium/high amount of terms is
    /// the `append_positions_with_offset` from `Postings`.
    /// We don't know which docsets hit, so we need to scan all of them to check if they contain the
    /// docid.
    /// The bucketing strategy groups less common DocSets together, so we can rule out the
    /// whole docset group in many cases.
    ///
    /// E.g. consider the phrase "th* world"
    /// It contains the term "the", which may occur in almost all documents.
    /// It may also contain 10_000s very rare terms like "theologian".
    ///
    /// For very low-frequency terms (sparse terms), we use `LoadedPostings` and aggregate
    /// their document IDs into a `BitSet`, which is more memory-efficient than using
    /// `SegmentPostings`. E.g. 100_000 terms with SegmentPostings would consume 184MB.
    /// `SegmentPostings` uses memory equivalent to 460 docids. The 100 docs limit should be
    /// fine as long as a term doesn't have too many positions per doc.
    ///
    /// ### Future Optimization:
    /// A larger performance improvement would be an additional partitioning of the space
    /// vertically of u16::MAX blocks, where we mark which docset ord has values in each block.
    /// E.g. partitioning in a index with 5 million documents this would reduce the number of
    /// docsets to scan to around 1/20 in the sparse term bucket where the terms only have a few
    /// docs. For higher cardinality buckets this is irrelevant as they are in most blocks.
    ///
    /// Use Roaring Bitmaps for sparse terms. The full bitvec is main memory consumer currently.
    #[inline(always)]
    pub(crate) fn get_union_from_term_infos(
        term_infos: &[TermInfo],
        reader: &SegmentReader,
        inverted_index: &InvertedIndexReader,
    ) -> crate::Result<UnionType> {
        if term_infos.len() <= STREAMING_UNION_MAX_TERMS {
            // No full-postings pre-pass or five document bitsets for a few terms.
            // Retain SimpleUnion's position deduplication (including repeated
            // readings at one position), term frequencies and phrase scoring.
            let postings = term_infos
                .iter()
                .map(|info| {
                    inverted_index
                        .read_postings_from_terminfo(info, IndexRecordOption::WithFreqsAndPositions)
                        .map(|posting| Box::new(posting) as Box<dyn Postings>)
                })
                .collect::<std::io::Result<Vec<_>>>()?;
            return Ok(SimpleUnion::build(postings));
        }
        if let Some(dominant_at) = dominant_streaming_term(term_infos) {
            // Quoted spellings commonly add a few rare terms to a very
            // frequent literal. Stream the dominant term, but keep a bucket
            // for the others rather than scanning 5..8 cursors per document.
            let direct = inverted_index.read_postings_from_terminfo(
                &term_infos[dominant_at],
                IndexRecordOption::WithFreqsAndPositions,
            )?;
            let others: Vec<_> = term_infos
                .iter()
                .enumerate()
                .filter(|(at, _)| *at != dominant_at)
                .map(|(_, info)| info.clone())
                .collect();
            let remainder =
                Self::get_bucketed_union_from_term_infos(&others, reader, inverted_index)?;
            return Ok(SimpleUnion::build(vec![
                Box::new(direct) as Box<dyn Postings>,
                Box::new(remainder),
            ]));
        }
        Self::get_bucketed_union_from_term_infos(term_infos, reader, inverted_index)
    }

    // Preserve the original bucket construction's visibility to the phrase
    // scorer optimizer; outlining this factory can inhibit cursor specialization.
    #[inline(always)]
    fn get_bucketed_union_from_term_infos(
        term_infos: &[TermInfo],
        reader: &SegmentReader,
        inverted_index: &InvertedIndexReader,
    ) -> crate::Result<UnionType> {
        let max_doc = reader.max_doc();

        // Buckets for sparse terms
        let mut sparse_buckets: Vec<(BitSet, Vec<LoadedPostings>)> =
            vec![(BitSet::with_max_value(max_doc), Vec::new())];

        // Buckets for other terms based on document frequency percentages:
        // - Bucket 0: Terms appearing in less than 0.1% of documents
        // - Bucket 1: Terms appearing in 0.1% to 1% of documents
        // - Bucket 2: Terms appearing in 1% to 10% of documents
        // - Bucket 3: Terms appearing in more than 10% of documents
        let mut buckets: Vec<(BitSet, Vec<SegmentPostings>)> = (0..4)
            .map(|_| (BitSet::with_max_value(max_doc), Vec::new()))
            .collect();

        const SPARSE_TERM_DOC_THRESHOLD: u32 = 100;

        for term_info in term_infos {
            let mut term_posting = inverted_index
                .read_postings_from_terminfo(term_info, IndexRecordOption::WithFreqsAndPositions)?;
            let num_docs = term_posting.doc_freq();

            if num_docs < SPARSE_TERM_DOC_THRESHOLD {
                let current_bucket = &mut sparse_buckets[0];
                let docset = LoadedPostings::load(&mut term_posting);
                for &doc in docset.doc_ids() {
                    current_bucket.0.insert(doc);
                }
                current_bucket.1.push(docset);

                // Move the bucket to the end if the term limit is reached
                if current_bucket.1.len() == 512 {
                    sparse_buckets.push((BitSet::with_max_value(max_doc), Vec::new()));
                    let end_index = sparse_buckets.len() - 1;
                    sparse_buckets.swap(0, end_index);
                }
            } else {
                // Calculate the percentage of documents the term appears in
                let doc_freq_percentage = (num_docs as f32) / (max_doc as f32) * 100.0;

                // Determine the appropriate bucket based on percentage thresholds
                let bucket_index = if doc_freq_percentage < 0.1 {
                    0
                } else if doc_freq_percentage < 1.0 {
                    1
                } else if doc_freq_percentage < 10.0 {
                    2
                } else {
                    3
                };
                let bucket = &mut buckets[bucket_index];

                // Add term postings to the appropriate bucket
                Self::add_to_bitset(inverted_index, term_info, &mut bucket.0)?;
                bucket.1.push(term_posting);

                // Move the bucket to the end if the term limit is reached
                if bucket.1.len() == 512 {
                    buckets.push((BitSet::with_max_value(max_doc), Vec::new()));
                    let end_index = buckets.len() - 1;
                    buckets.swap(bucket_index, end_index);
                }
            }
        }

        // Build unions for sparse term buckets
        let sparse_term_docsets: Vec<_> = sparse_buckets
            .into_iter()
            .filter(|(_, postings)| !postings.is_empty())
            .map(|(bitset, postings)| {
                BitSetPostingUnion::build(postings, BitSetDocSet::from(bitset))
            })
            .collect();
        let sparse_term_unions = SimpleUnion::build(sparse_term_docsets);

        // Build unions for other term buckets
        let bitset_unions_per_bucket: Vec<_> = buckets
            .into_iter()
            .filter(|(_, postings)| !postings.is_empty())
            .map(|(bitset, postings)| {
                BitSetPostingUnion::build(postings, BitSetDocSet::from(bitset))
            })
            .collect();
        let other_union = SimpleUnion::build(bitset_unions_per_bucket);

        let union: SimpleUnion<Box<dyn Postings + 'static>> =
            SimpleUnion::build(vec![Box::new(sparse_term_unions), Box::new(other_union)]);

        // Return a union of sparse term unions and other term unions
        Ok(union)
    }
}

/// Streams the terms matched by `automaton`, failing as soon as the running `num_terms`
/// exceeds `max_expansions` instead of after the whole dictionary scan.
fn match_term_infos_within_budget<A>(
    term_dict: &TermDictionary,
    automaton: A,
    num_terms: &mut usize,
    max_expansions: u32,
) -> crate::Result<Vec<TermInfo>>
where
    A: Automaton,
    A::State: Clone,
{
    let mut term_stream = term_dict.search(automaton).into_stream()?;
    let mut term_infos = Vec::new();
    while term_stream.advance() {
        *num_terms += 1;
        if *num_terms > max_expansions as usize {
            return Err(crate::TantivyError::InvalidArgument(format!(
                "Phrase query exceeded max expansions {num_terms}"
            )));
        }
        term_infos.push(term_stream.value().clone());
    }
    Ok(term_infos)
}

impl<A> Weight for RegexPhraseWeight<A>
where
    A: Automaton + Send + Sync + 'static,
    A::State: Clone,
{
    fn scorer(&self, reader: &SegmentReader, boost: Score) -> crate::Result<Box<dyn Scorer>> {
        if let Some(scorer) = self.phrase_scorer(reader, boost)? {
            Ok(Box::new(scorer))
        } else {
            Ok(Box::new(EmptyScorer))
        }
    }

    fn explain(&self, reader: &SegmentReader, doc: DocId) -> crate::Result<Explanation> {
        let scorer_opt = self.phrase_scorer(reader, 1.0)?;
        if scorer_opt.is_none() {
            return Err(does_not_match(doc));
        }
        let mut scorer = scorer_opt.unwrap();
        if scorer.seek(doc) != doc {
            return Err(does_not_match(doc));
        }
        let fieldnorm_reader = self.fieldnorm_reader(reader)?;
        let fieldnorm_id = fieldnorm_reader.fieldnorm_id(doc);
        let phrase_count = scorer.phrase_count();
        let mut explanation = Explanation::new("Phrase Scorer", scorer.score());
        if let Some(similarity_weight) = self.similarity_weight_opt.as_ref() {
            explanation.add_detail(similarity_weight.explain(fieldnorm_id, phrase_count));
        }
        Ok(explanation)
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;
    use rand::seq::SliceRandom;

    use super::super::tests::create_index;
    use crate::docset::TERMINATED;
    use crate::query::{wildcard_query_to_regex_str, EnableScoring, RegexPhraseQuery};
    use crate::DocSet;

    #[test]
    fn dominant_streaming_term_respects_size_skew_tie_and_overflow_boundaries() {
        use super::{dominant_streaming_term, TermInfo};
        let pick = |freqs: &[u32]| {
            dominant_streaming_term(
                &freqs
                    .iter()
                    .map(|&doc_freq| TermInfo {
                        doc_freq,
                        ..TermInfo::default()
                    })
                    .collect::<Vec<_>>(),
            )
        };
        assert_eq!(pick(&[10, 1, 1, 1]), None); // the direct <=4 path owns these
        assert_eq!(pick(&[1; 5]), None);
        assert_eq!(pick(&[1; 8]), None);
        assert_eq!(pick(&[10, 1, 1, 1, 1]), Some(0));
        assert_eq!(pick(&[4, 1, 1, 1, 1]), Some(0)); // exact dominance tie
        assert_eq!(pick(&[1, 1, 4, 1, 1]), Some(2));
        assert_eq!(pick(&[8, 1, 1, 1, 1, 1, 1, 1]), Some(0));
        assert_eq!(pick(&[7, 1, 1, 1, 1, 1, 1, 1]), Some(0));
        assert_eq!(pick(&[100, 1, 1, 1, 1, 1, 1, 1, 1]), None);
        assert_eq!(pick(&[u32::MAX; 8]), None);
        assert_eq!(pick(&[u32::MAX, 1, 1, 1, 1]), Some(0));
    }

    /// Duplicate readings share their position, and must count as one phrase.
    fn small_union_fixture(documents: usize) -> crate::Result<crate::Index> {
        use crate::schema::{Schema, TEXT};
        use crate::tokenizer::{PreTokenizedString, Token};
        use crate::TantivyDocument;
        let mut schema = Schema::builder();
        let field = schema.add_text_field("text", TEXT);
        let index = crate::Index::create_in_ram(schema.build());
        let mut writer = index.writer_for_tests()?;
        for doc in 0..documents {
            let mut document = TantivyDocument::default();
            if doc % 4 == 0 {
                document.add_text(field, "j");
            } else {
                let tokens = [
                    ("a", 0),
                    ("a", 0),
                    ("b", 1),
                    ("b", 1),
                    ("a", 2),
                    ("c", 3),
                    ("d", 4),
                    ("e", 5),
                    ("f", 6),
                    ("g", 7),
                    ("h", 8),
                    ("i", 9),
                ]
                .into_iter()
                .map(|(text, position)| Token {
                    text: text.into(),
                    position,
                    offset_from: position * 2,
                    offset_to: position * 2 + 1,
                    ..Token::default()
                })
                .collect();
                document.add_pre_tokenized_text(
                    field,
                    PreTokenizedString {
                        text: "a b a c d e f g h i".into(),
                        tokens,
                    },
                );
            }
            if doc % 32 == 1 {
                document.add_text(field, "s0 s1 s2 s3 s4 s5 s6");
            }
            writer.add_document(document)?;
        }
        writer.commit()?;
        Ok(index)
    }

    #[test]
    fn small_unions_keep_bucketed_frequency_positions_and_seeks() -> crate::Result<()> {
        use super::RegexPhraseWeight;
        use crate::postings::Postings;
        use crate::Term;
        // Exercise the old sparse LoadedPostings path and dense SegmentPostings path.
        for documents in [16, 256] {
            let index = small_union_fixture(documents)?;
            let field = index.schema().get_field("text")?;
            let reader: crate::IndexReader = index.reader()?;
            let searcher = reader.searcher();
            for segment in searcher.segment_readers() {
                let inverted = segment.inverted_index(field)?;
                for words in [
                    vec!["a"],
                    vec!["a", "j"],
                    vec!["a", "b", "c", "j"],
                    vec!["a", "b", "c", "d", "e", "f", "g", "j"],
                    vec!["a", "b", "c", "d", "e", "f", "g", "h", "j"],
                    vec!["a", "b", "c", "d", "j"],
                    vec!["a", "s0", "s1", "s2", "s3"],
                    vec!["a", "s0", "s1", "s2", "s3", "s4", "s5", "s6"],
                ] {
                    let term_count = words.len();
                    let infos = words
                        .iter()
                        .map(|word| {
                            inverted
                                .get_term_info(&Term::from_field_text(field, word))
                                .map(Option::unwrap)
                        })
                        .collect::<std::io::Result<Vec<_>>>()?;
                    for seek in [false, true] {
                        let mut direct =
                            RegexPhraseWeight::<tantivy_fst::Regex>::get_union_from_term_infos(
                                &infos, segment, &inverted,
                            )?;
                        let mut reference = RegexPhraseWeight::<tantivy_fst::Regex>::get_bucketed_union_from_term_infos(&infos, segment, &inverted)?;
                        // Streaming unions estimate by the largest child; buckets
                        // know the exact union cardinality. Both remain useful hints.
                        assert!(direct.size_hint() <= reference.size_hint());
                        if term_count == 1 {
                            assert_eq!(direct.size_hint(), reference.size_hint());
                        }
                        loop {
                            assert_eq!(direct.doc(), reference.doc());
                            if direct.doc() == TERMINATED {
                                break;
                            }
                            assert_eq!(direct.term_freq(), reference.term_freq());
                            let (mut left, mut right) = (Vec::new(), Vec::new());
                            direct.positions_with_offset(7, &mut left);
                            reference.positions_with_offset(7, &mut right);
                            assert_eq!(left, right);
                            assert!(left.windows(2).all(|w| w[0] < w[1]));
                            if term_count == 1 {
                                assert_eq!(left, [7, 9]);
                            }
                            let at = direct.doc();
                            if seek {
                                assert_eq!(direct.seek(at), reference.seek(at));
                                assert_eq!(
                                    direct.seek(at.saturating_add(3)),
                                    reference.seek(at.saturating_add(3))
                                );
                            } else {
                                assert_eq!(direct.advance(), reference.advance());
                            }
                        }
                        assert_eq!(direct.seek(TERMINATED), reference.seek(TERMINATED));
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn small_union_phrase_scores_match_bucketed_path_with_repeated_readings_and_alternatives(
    ) -> crate::Result<()> {
        use super::super::PhraseScorer;
        use super::{match_term_infos_within_budget, RegexPhraseWeight};
        use crate::query::{EnableScoring, RegexPhraseQuery, Scorer};
        for documents in [16, 256] {
            let index = small_union_fixture(documents)?;
            let field = index.schema().get_field("text")?;
            let reader: crate::IndexReader = index.reader()?;
            let searcher = reader.searcher();
            for patterns in [
                vec!["a", "b"],
                vec!["a", "b|c"],
                vec!["a", "b", "a"],
                vec!["missing", "b"],
                vec!["a|b|c|d", "e|f|g|h"],
                vec!["a|b|c|d|e|f|g|h", "i|j"],
                vec!["a|b|c|d|e|f|g|h|i", "j"],
                vec!["a|s0|s1|s2|s3|s4|s5|s6", "b"],
            ] {
                let query = RegexPhraseQuery::new(
                    field,
                    patterns.into_iter().map(str::to_string).collect(),
                );
                let weight =
                    query.regex_phrase_weight(EnableScoring::enabled_from_searcher(&searcher))?;
                for segment in searcher.segment_readers() {
                    let inverted = segment.inverted_index(field)?;
                    let mut terms = 0;
                    let mut old_postings = Vec::new();
                    for (offset, automaton) in &weight.phrase_terms {
                        let infos = match_term_infos_within_budget(
                            inverted.terms(),
                            automaton.as_ref(),
                            &mut terms,
                            weight.max_expansions,
                        )?;
                        old_postings.push((*offset, RegexPhraseWeight::<tantivy_fst::Regex>::get_bucketed_union_from_term_infos(&infos, segment, &inverted)?));
                    }
                    let mut reference = PhraseScorer::new(
                        old_postings,
                        weight
                            .similarity_weight_opt
                            .as_ref()
                            .map(|w| w.boost_by(1.5)),
                        weight.fieldnorm_reader(segment)?,
                        weight.slop,
                    );
                    let direct = weight.phrase_scorer(segment, 1.5)?;
                    let Some(mut direct) = direct else {
                        assert_eq!(reference.doc(), TERMINATED);
                        continue;
                    };
                    loop {
                        assert_eq!(direct.doc(), reference.doc());
                        if direct.doc() == TERMINATED {
                            break;
                        }
                        assert_eq!(direct.phrase_count(), reference.phrase_count());
                        assert_eq!(direct.score(), reference.score());
                        direct.advance();
                        reference.advance();
                    }
                }
            }
        }
        Ok(())
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(50))]
        #[test]
        fn test_phrase_regex_with_random_strings(mut random_strings in proptest::collection::vec("[c-z ]{0,10}", 1..100), num_occurrences in 1..150_usize) {
            let mut rng = rand::rng();

            // Insert "aaa ccc" the specified number of times into the list
            for _ in 0..num_occurrences {
                random_strings.push("aaa ccc".to_string());
            }
            // Shuffle the list, which now contains random strings and the inserted "aaa ccc"
            random_strings.shuffle(&mut rng);

            // Compute the positions of "aaa ccc" after the shuffle
            let aaa_ccc_positions: Vec<usize> = random_strings
                .iter()
                .enumerate()
                .filter_map(|(idx, s)| if s == "aaa ccc" { Some(idx) } else { None })
                .collect();

            // Create the index with random strings and the fixed string "aaa ccc"
            let index = create_index(&random_strings.iter().map(AsRef::as_ref).collect::<Vec<&str>>())?;
            let schema = index.schema();
            let text_field = schema.get_field("text").unwrap();
            let searcher = index.reader()?.searcher();

            let phrase_query = RegexPhraseQuery::new(text_field, vec![wildcard_query_to_regex_str("a*"), wildcard_query_to_regex_str("c*")]);

            let enable_scoring = EnableScoring::enabled_from_searcher(&searcher);
            let phrase_weight = phrase_query.regex_phrase_weight(enable_scoring).unwrap();
            let mut phrase_scorer = phrase_weight
                .phrase_scorer(searcher.segment_reader(0u32), 1.0)?
                .unwrap();

            // Check if the scorer returns the correct document positions for "aaa ccc"
            for expected_doc in aaa_ccc_positions {
                prop_assert_eq!(phrase_scorer.doc(), expected_doc as u32);
                prop_assert_eq!(phrase_scorer.phrase_count(), 1);
                phrase_scorer.advance();
            }
            prop_assert_eq!(phrase_scorer.advance(), TERMINATED);
        }
    }

    #[test]
    pub fn test_phrase_regex_invalid_pattern_fails_at_weight() -> crate::Result<()> {
        let index = create_index(&["a b"])?;
        let text_field = index.schema().get_field("text").unwrap();
        let searcher = index.reader()?.searcher();
        let phrase_query = RegexPhraseQuery::new(text_field, vec!["a".into(), "(".into()]);
        let enable_scoring = EnableScoring::enabled_from_searcher(&searcher);
        assert!(matches!(
            phrase_query.regex_phrase_weight(enable_scoring),
            Err(crate::TantivyError::InvalidArgument(_))
        ));
        Ok(())
    }

    #[test]
    pub fn test_phrase_regexes_are_compiled_once_and_shared() -> crate::Result<()> {
        let index = create_index(&["a b"])?;
        let text_field = index.schema().get_field("text").unwrap();
        let searcher = index.reader()?.searcher();
        let phrase_query = RegexPhraseQuery::new(text_field, vec!["a.*".into(), "b".into()]);
        let first = phrase_query.regexes()?.as_ptr();
        assert_eq!(phrase_query.regexes()?.as_ptr(), first);

        let enable_scoring = EnableScoring::enabled_from_searcher(&searcher);
        let _weight = phrase_query.regex_phrase_weight(enable_scoring)?;
        let clone = phrase_query.clone();
        let _clone_weight = clone.regex_phrase_weight(enable_scoring)?;
        // The query, its clone and both weights hold the same automata.
        for regex in phrase_query.regexes()? {
            assert_eq!(std::sync::Arc::strong_count(regex), 4);
        }
        Ok(())
    }

    #[test]
    pub fn test_phrase_from_regexes_uses_the_given_automata() -> crate::Result<()> {
        use std::sync::Arc;

        use tantivy_fst::Regex;

        use crate::collector::Count;

        let index = create_index(&["a b", "aa b", "b a", "a c"])?;
        let text_field = index.schema().get_field("text").unwrap();
        let searcher = index.reader()?.searcher();
        let regex_a = Arc::new(Regex::new("a.*").unwrap());
        let regex_b = Arc::new(Regex::new("b").unwrap());
        let from_regexes = RegexPhraseQuery::from_regexes(
            text_field,
            vec![
                (1, "b".into(), regex_b.clone()),
                (0, "a.*".into(), regex_a.clone()),
            ],
            0,
        );
        let regexes = from_regexes.regexes()?;
        assert!(Arc::ptr_eq(&regexes[0], &regex_a));
        assert!(Arc::ptr_eq(&regexes[1], &regex_b));

        let from_patterns = RegexPhraseQuery::new(text_field, vec!["a.*".into(), "b".into()]);
        assert_eq!(searcher.search(&from_regexes, &Count)?, 2);
        assert_eq!(searcher.search(&from_patterns, &Count)?, 2);
        Ok(())
    }

    #[test]
    pub fn test_phrase_count() -> crate::Result<()> {
        let index = create_index(&["a c", "a a b d a b c", " a b"])?;
        let schema = index.schema();
        let text_field = schema.get_field("text").unwrap();
        let searcher = index.reader()?.searcher();
        let phrase_query = RegexPhraseQuery::new(text_field, vec!["a".into(), "b".into()]);
        let enable_scoring = EnableScoring::enabled_from_searcher(&searcher);
        let phrase_weight = phrase_query.regex_phrase_weight(enable_scoring).unwrap();
        let mut phrase_scorer = phrase_weight
            .phrase_scorer(searcher.segment_reader(0u32), 1.0)?
            .unwrap();
        assert_eq!(phrase_scorer.doc(), 1);
        assert_eq!(phrase_scorer.phrase_count(), 2);
        assert_eq!(phrase_scorer.advance(), 2);
        assert_eq!(phrase_scorer.doc(), 2);
        assert_eq!(phrase_scorer.phrase_count(), 1);
        assert_eq!(phrase_scorer.advance(), TERMINATED);
        Ok(())
    }

    #[test]
    pub fn test_phrase_wildcard() -> crate::Result<()> {
        let index = create_index(&["a c", "a aa b d ad b c", " ac b", "bac b"])?;
        let schema = index.schema();
        let text_field = schema.get_field("text").unwrap();
        let searcher = index.reader()?.searcher();
        let phrase_query = RegexPhraseQuery::new(text_field, vec!["a.*".into(), "b".into()]);
        let enable_scoring = EnableScoring::enabled_from_searcher(&searcher);
        let phrase_weight = phrase_query.regex_phrase_weight(enable_scoring).unwrap();
        let mut phrase_scorer = phrase_weight
            .phrase_scorer(searcher.segment_reader(0u32), 1.0)?
            .unwrap();
        assert_eq!(phrase_scorer.doc(), 1);
        assert_eq!(phrase_scorer.phrase_count(), 2);
        assert_eq!(phrase_scorer.advance(), 2);
        assert_eq!(phrase_scorer.doc(), 2);
        assert_eq!(phrase_scorer.phrase_count(), 1);
        assert_eq!(phrase_scorer.advance(), TERMINATED);

        Ok(())
    }

    #[test]
    pub fn test_phrase_regex() -> crate::Result<()> {
        let index = create_index(&["ba b", "a aa b d ad b c", "bac b"])?;
        let schema = index.schema();
        let text_field = schema.get_field("text").unwrap();
        let searcher = index.reader()?.searcher();
        let phrase_query = RegexPhraseQuery::new(text_field, vec!["b?a.*".into(), "b".into()]);
        let enable_scoring = EnableScoring::enabled_from_searcher(&searcher);
        let phrase_weight = phrase_query.regex_phrase_weight(enable_scoring).unwrap();
        let mut phrase_scorer = phrase_weight
            .phrase_scorer(searcher.segment_reader(0u32), 1.0)?
            .unwrap();
        assert_eq!(phrase_scorer.doc(), 0);
        assert_eq!(phrase_scorer.phrase_count(), 1);
        assert_eq!(phrase_scorer.advance(), 1);
        assert_eq!(phrase_scorer.phrase_count(), 2);
        assert_eq!(phrase_scorer.advance(), 2);
        assert_eq!(phrase_scorer.doc(), 2);
        assert_eq!(phrase_scorer.phrase_count(), 1);
        assert_eq!(phrase_scorer.advance(), TERMINATED);

        Ok(())
    }

    #[test]
    pub fn test_phrase_regex_with_slop() -> crate::Result<()> {
        let index = create_index(&["aaa bbb ccc ___ abc ddd bbb ccc"])?;
        let schema = index.schema();
        let text_field = schema.get_field("text").unwrap();
        let searcher = index.reader()?.searcher();
        let mut phrase_query = RegexPhraseQuery::new(text_field, vec!["a.*".into(), "c.*".into()]);
        phrase_query.set_slop(1);
        let enable_scoring = EnableScoring::enabled_from_searcher(&searcher);
        let phrase_weight = phrase_query.regex_phrase_weight(enable_scoring).unwrap();
        let mut phrase_scorer = phrase_weight
            .phrase_scorer(searcher.segment_reader(0u32), 1.0)?
            .unwrap();
        assert_eq!(phrase_scorer.doc(), 0);
        assert_eq!(phrase_scorer.phrase_count(), 1);
        assert_eq!(phrase_scorer.advance(), TERMINATED);

        phrase_query.set_slop(2);
        let enable_scoring = EnableScoring::enabled_from_searcher(&searcher);
        let phrase_weight = phrase_query.regex_phrase_weight(enable_scoring).unwrap();
        let mut phrase_scorer = phrase_weight
            .phrase_scorer(searcher.segment_reader(0u32), 1.0)?
            .unwrap();
        assert_eq!(phrase_scorer.doc(), 0);
        assert_eq!(phrase_scorer.phrase_count(), 2);
        assert_eq!(phrase_scorer.advance(), TERMINATED);

        Ok(())
    }

    #[test]
    pub fn test_phrase_regex_double_wildcard() -> crate::Result<()> {
        let index = create_index(&["baaab bccccb"])?;
        let schema = index.schema();
        let text_field = schema.get_field("text").unwrap();
        let searcher = index.reader()?.searcher();
        let phrase_query = RegexPhraseQuery::new(
            text_field,
            vec![
                wildcard_query_to_regex_str("*a*"),
                wildcard_query_to_regex_str("*c*"),
            ],
        );
        let enable_scoring = EnableScoring::enabled_from_searcher(&searcher);
        let phrase_weight = phrase_query.regex_phrase_weight(enable_scoring).unwrap();
        let mut phrase_scorer = phrase_weight
            .phrase_scorer(searcher.segment_reader(0u32), 1.0)?
            .unwrap();
        assert_eq!(phrase_scorer.doc(), 0);
        assert_eq!(phrase_scorer.phrase_count(), 1);
        assert_eq!(phrase_scorer.advance(), TERMINATED);
        Ok(())
    }

    #[test]
    pub fn test_phrase_regex_max_expansions_counts_all_terms() -> crate::Result<()> {
        use crate::collector::Count;

        let index = create_index(&["a1 b", "a2 b", "a3 b", "a4 c"])?;
        let text_field = index.schema().get_field("text").unwrap();
        let searcher = index.reader()?.searcher();
        let mut query = RegexPhraseQuery::new(text_field, vec!["a.*".into(), "b".into()]);
        query.set_max_expansions(5);
        assert_eq!(searcher.search(&query, &Count)?, 3);
        query.set_max_expansions(4);
        let err = searcher.search(&query, &Count).unwrap_err();
        assert!(matches!(
            err,
            crate::TantivyError::InvalidArgument(ref msg)
                if msg.starts_with("Phrase query exceeded max expansions")
        ));
        Ok(())
    }

    #[test]
    pub fn test_match_term_infos_stops_at_the_budget() -> crate::Result<()> {
        use std::sync::atomic::{AtomicUsize, Ordering};

        use tantivy_fst::Automaton;

        use super::match_term_infos_within_budget;

        struct CountingMatches<'a>(&'a AtomicUsize);
        impl Automaton for CountingMatches<'_> {
            type State = ();
            fn start(&self) {}
            fn is_match(&self, _: &()) -> bool {
                self.0.fetch_add(1, Ordering::Relaxed);
                true
            }
            fn accept(&self, _: &(), _: u8) {}
        }

        let texts: Vec<String> = (0..200).map(|i| format!("t{i}")).collect();
        let index = create_index(&texts)?;
        let text_field = index.schema().get_field("text").unwrap();
        let searcher = index.reader()?.searcher();
        let inverted_index = searcher.segment_reader(0u32).inverted_index(text_field)?;

        let matches = AtomicUsize::new(0);
        let mut num_terms = 0;
        let result = match_term_infos_within_budget(
            inverted_index.terms(),
            CountingMatches(&matches),
            &mut num_terms,
            10,
        );
        assert!(result.is_err());
        assert_eq!(num_terms, 11);
        // A full scan would visit all 200 matching terms.
        assert!(matches.load(Ordering::Relaxed) < 50);

        let mut num_terms = 0;
        let term_infos = match_term_infos_within_budget(
            inverted_index.terms(),
            CountingMatches(&AtomicUsize::new(0)),
            &mut num_terms,
            200,
        )?;
        assert_eq!(term_infos.len(), 200);
        Ok(())
    }

    #[test]
    pub fn test_phrase_regex_sparse_and_dense_buckets() -> crate::Result<()> {
        use crate::collector::Count;

        // 1200 sparse terms overflow a 512-term bucket; "wdense" is not sparse.
        let mut texts: Vec<String> = (0..1200).map(|i| format!("w{i} x")).collect();
        texts.extend((0..150).map(|_| "wdense x".to_string()));
        texts.extend((0..150).map(|_| "x wdense".to_string()));
        let index = create_index(&texts)?;
        let text_field = index.schema().get_field("text").unwrap();
        let searcher = index.reader()?.searcher();
        let query = RegexPhraseQuery::new(text_field, vec!["w.*".into(), "x".into()]);
        assert_eq!(searcher.search(&query, &Count)?, 1350);
        let query = RegexPhraseQuery::new(text_field, vec!["w1.*".into(), "x".into()]);
        // w1, w10..w19, w100..w199, w1000..w1199
        assert_eq!(searcher.search(&query, &Count)?, 1 + 10 + 100 + 200);
        Ok(())
    }

    #[test]
    pub fn test_phrase_from_automata_accepts_any_automaton() -> crate::Result<()> {
        use std::sync::Arc;

        use crate::collector::{Count, TopDocs};
        use crate::query::{DfaWrapper, FuzzyTermQuery};
        use crate::Term;

        let index = create_index(&["hello world", "help world", "hello there", "world hello"])?;
        let text_field = index.schema().get_field("text").unwrap();
        let searcher = index.reader()?.searcher();
        let fuzzy = |text: &str, distance: u8| -> crate::Result<Arc<DfaWrapper>> {
            let query =
                FuzzyTermQuery::new(Term::from_field_text(text_field, text), distance, true);
            Ok(Arc::new(query.automaton()?))
        };
        let query = RegexPhraseQuery::from_automata(
            text_field,
            vec![
                (1, "world".into(), fuzzy("world", 0)?),
                (0, "helo".into(), fuzzy("helo", 1)?),
            ],
            0,
        );
        assert_eq!(query.automata()?.len(), 2);
        assert_eq!(searcher.search(&query, &Count)?, 2);
        let top_docs = searcher.search(&query, &TopDocs::with_limit(10).order_by_score())?;
        let mut docs: Vec<u32> = top_docs.iter().map(|(_, addr)| addr.doc_id).collect();
        docs.sort();
        assert_eq!(docs, vec![0, 1]);
        Ok(())
    }
}
