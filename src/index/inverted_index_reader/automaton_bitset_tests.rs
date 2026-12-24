use std::io;
use std::ops::Range;
use std::sync::Arc;

use common::HasLen;
use futures_util::stream::{self, BoxStream, StreamExt};
use tantivy_fst::{automaton::AlwaysMatch, Regex};

use super::InvertedIndexReader;
use crate::directory::{FileHandle, FileSlice, OwnedBytes};
use crate::schema::{Schema, STRING};
use crate::{Executor, Index, IndexWriter, TantivyDocument};

async fn run_on(
    executor: &Executor,
    task: Box<dyn FnOnce() -> io::Result<()> + Send>,
) -> io::Result<()> {
    executor
        .spawn_blocking(task)
        .await
        .map_err(|_| io::Error::other("task panicked"))?
}

#[test]
fn test_create_bitset_for_automaton() -> crate::Result<()> {
    let mut schema_builder = Schema::builder();
    let field = schema_builder.add_text_field("field", STRING);
    let index = Index::create_in_ram(schema_builder.build());
    let mut writer: IndexWriter = index.writer_for_tests()?;
    writer.add_document(doc!(field => "apple", field => "banana"))?;
    writer.add_document(doc!(field => "apricot"))?;
    writer.add_document(doc!(field => "banana", field => "berry"))?;
    writer.add_document(doc!(field => "carrot"))?;
    // Exercise full postings blocks as well as short lists and duplicate matches.
    for _ in 0..260 {
        writer.add_document(doc!(field => "apple", field => "apricot"))?;
    }
    writer.commit()?;
    let searcher = index.reader()?.searcher();
    let segment_reader = searcher.segment_reader(0);
    let inverted_index = segment_reader.inverted_index(field)?;
    let executor = Executor::multi_thread(1, "warmup-test-")?;
    for (pattern, expected) in [
        ("b.*", vec![0, 2]),
        ("z.*", vec![]),
        ("a.*", [vec![0, 1], (4..264).collect()].concat()),
        ("apple|berry", [vec![0, 2], (4..264).collect()].concat()),
        (".*", (0..264).collect()),
    ] {
        let bitset = futures::executor::block_on(inverted_index.create_bitset_for_automaton(
            Regex::new(pattern).unwrap(),
            segment_reader.max_doc(),
            |task| run_on(&executor, task),
        ))?;
        assert_eq!(bitset.len(), expected.len());
        let docs = (0..segment_reader.max_doc()).filter(|&doc| bitset.contains(doc));
        itertools::assert_equal(docs, expected);
    }
    Ok(())
}

#[test]
fn test_create_bitset_for_automaton_empty_index() -> crate::Result<()> {
    let inverted_index = InvertedIndexReader::empty(crate::schema::IndexRecordOption::Basic);
    let executor = Executor::single_thread();
    let bitset = futures::executor::block_on(inverted_index.create_bitset_for_automaton(
        Regex::new(".*").unwrap(),
        0,
        |task| run_on(&executor, task),
    ))?;
    assert_eq!(bitset.len(), 0);
    Ok(())
}

#[derive(Debug)]
struct StreamingPostings {
    postings_file_bytes: OwnedBytes,
    skipped: Range<usize>,
}

impl HasLen for StreamingPostings {
    fn len(&self) -> usize {
        self.postings_file_bytes.len()
    }
}

impl FileHandle for StreamingPostings {
    fn read_bytes(&self, _: Range<usize>) -> io::Result<OwnedBytes> {
        panic!("postings must be streamed");
    }

    fn stream_ranges(
        &self,
        ranges: Box<dyn Iterator<Item = Range<usize>> + Send>,
    ) -> BoxStream<'_, io::Result<OwnedBytes>> {
        stream::iter(ranges.map(|range| {
            assert!(range.end <= self.skipped.start || range.start >= self.skipped.end);
            Ok(self.postings_file_bytes.slice(range))
        }))
        .boxed()
    }
}

#[test]
fn streams_matching_lists_across_decode_batches() -> crate::Result<()> {
    let mut schema = Schema::builder();
    let field = schema.add_text_field("field", STRING);
    let index = Index::create_in_ram(schema.build());
    let mut writer: IndexWriter = index.writer_with_num_threads(1, 64_000_000)?;
    // Enough singleton lists to exceed the 1 MiB decode batch target.
    let mut doc = TantivyDocument::default();
    for i in 0..32_000 {
        doc.add_text(field, format!("match{i:05}"));
    }
    writer.add_document(doc)?;
    writer.add_document(doc!(field => "skip"))?;
    writer.add_document(doc!(field => "z"))?;
    writer.commit()?;

    let searcher = index.reader()?.searcher();
    assert_eq!(searcher.segment_readers().len(), 1);
    let source = searcher.segment_reader(0).inverted_index(field)?;
    let mut reader = InvertedIndexReader::empty(source.record_option);
    reader.termdict = source.termdict.clone();
    let skipped = reader.termdict.get(b"skip")?.unwrap().postings_range;
    let postings_file_bytes = source.postings_file_slice.read_bytes()?;
    let executor = Executor::multi_thread(1, "bitset-test-")?;
    reader.postings_file_slice = FileSlice::new(Arc::new(StreamingPostings {
        postings_file_bytes,
        skipped,
    }));
    let bitset = futures::executor::block_on(reader.create_bitset_for_automaton(
        Regex::new("match.*|z").unwrap(),
        3,
        |task| run_on(&executor, task),
    ))?;
    assert_eq!(bitset.len(), 2);
    assert!(bitset.contains(0) && bitset.contains(2));
    // A broad block selector must still apply the byte predicate on every key.
    let filtered = futures::executor::block_on(reader.create_bitset_for_matching_terms(
        Regex::new(".*").unwrap(),
        Some(|term: &[u8]| term.starts_with(b"match") || term == b"z"),
        3,
        |task| run_on(&executor, task),
    ))?;
    assert_eq!(filtered.len(), 2);
    assert!(filtered.contains(0) && filtered.contains(2));
    let block_count = reader.termdict.num_blocks();
    assert!(block_count > 2);
    let filtered =
        futures::executor::block_on(reader.create_bitset_for_matching_terms_with_blocks(
            Regex::new(".*").unwrap(),
            Some(|term: &[u8]| term == b"match00000" || term == b"z"),
            Some((block_count, vec![0, (block_count - 1) as u32])),
            3,
            |task| run_on(&executor, task),
        ))?;
    assert_eq!(filtered.len(), 2);
    assert!(filtered.contains(0) && filtered.contains(2));
    assert!(reader
        .termdict
        .block_ranges_by_id(block_count - 1, vec![0], &AlwaysMatch)
        .is_err());
    assert!(reader
        .termdict
        .block_ranges_by_id(block_count, vec![1, 0], &AlwaysMatch)
        .is_err());
    assert!(reader
        .termdict
        .block_ranges_by_id(block_count, vec![block_count as u32], &AlwaysMatch)
        .is_err());
    Ok(())
}

#[test]
fn selected_dictionary_blocks_keep_json_path_pruning() -> crate::Result<()> {
    let mut schema = Schema::builder();
    let field = schema.add_text_field("field", STRING);
    let index = Index::create_in_ram(schema.build());
    let mut writer = index.writer_with_num_threads(1, 24_000_000)?;
    // STRING retains the same encoded path, NUL separator and type-byte layout
    // used by JSON. Unrelated paths contain the same matching text.
    // Vary the bytes before the padding so prefix compression cannot place all
    // unrelated terms in a single block.
    let padding = "0123456789abcdef".repeat(16);
    for (path, num_terms) in [("a", 512), ("target", 3), ("z", 512)] {
        let mut doc = TantivyDocument::default();
        for suffix in 0..num_terms {
            doc.add_text(field, format!("{path}\0sneedle{suffix:05}-{padding}"));
        }
        writer.add_document(doc)?;
    }
    writer.commit()?;

    let searcher = index.reader()?.searcher();
    let segment = searcher.segment_reader(0);
    let reader = segment.inverted_index(field)?;
    let dictionary = reader.terms();
    let block_count = dictionary.num_blocks();
    let all: Vec<u32> = (0..block_count as u32).collect();
    let all_ranges = dictionary.block_ranges_by_id(block_count, all.clone(), &AlwaysMatch)?;
    let regex = || Regex::new(r"target\x00s.*needle.*").unwrap();
    let exact = dictionary.candidate_block_ranges(&regex());
    assert!(
        !exact.0.is_empty(),
        "fixture must include a target-path block"
    );
    let unrelated = all_ranges
        .1
        .iter()
        .position(|ord| exact.1.binary_search(ord).is_err())
        .expect("fixture must include a block outside the target path");
    let mut sparse: Vec<_> = exact
        .1
        .iter()
        .map(|ord| all_ranges.1.binary_search(ord).unwrap() as u32)
        .collect();
    sparse.push(unrelated as u32);
    sparse.sort_unstable();
    let executor = Executor::single_thread();
    let unpruned = futures::executor::block_on(reader.create_bitset_for_automaton(
        regex(),
        segment.max_doc(),
        |task| run_on(&executor, task),
    ))?;
    assert_eq!(unpruned.len(), 1);
    assert!(unpruned.contains(1));

    for selected in [sparse, all] {
        let ranges = dictionary.block_ranges_by_id(block_count, selected.clone(), &regex())?;
        assert_eq!(ranges, exact);
        assert!(!ranges.0.contains(&all_ranges.0[unrelated]));

        let pruned =
            futures::executor::block_on(reader.create_bitset_for_matching_terms_with_blocks(
                regex(),
                Some(|key: &[u8]| {
                    key.starts_with(b"target\0s") && key.windows(6).any(|w| w == b"needle")
                }),
                Some((block_count, selected)),
                segment.max_doc(),
                |task| run_on(&executor, task),
            ))?;
        assert_eq!(pruned.len(), 1);
        assert!(pruned.contains(1));
    }
    Ok(())
}
