//! Oracle for records of another crate's type in stored state (`persist::Record`, ALICE-Law G8).
//!
//! The expected bytes are built by hand from the format table in `src/persist.rs` (tag 11: the
//! record's format identifier, a `u32` length, the record's own bytes), never by calling the
//! encoder. The last tests pin the encodings and identifiers this release already had, so adding
//! the record entry is shown to leave every earlier byte and identifier where it was.

use alice_sync::crdt::OrSet;
use alice_sync::persist::{decode_state, encode_state, PersistError, PersistRecord, Record};
use alice_sync::semantics::SemanticsMismatch;
use alice_sync::{SYNC_SEMANTICS_ID, SYNC_STATE_SEMANTICS_ID};

const fn padded(name: &[u8]) -> [u8; 32] {
    let mut out = [0u8; 32];
    let mut i = 0;
    while i < name.len() {
        out[i] = name[i];
        i += 1;
    }
    out
}

const ANSWER_V1: [u8; 32] = padded(b"example.answer.v1");
const ANSWER_V2: [u8; 32] = padded(b"example.answer.v2");

/// One answer: who, which item, the text typed, whether it was right
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct Answer {
    account: u8,
    item: u32,
    text: String,
    correct: bool,
}

fn answer_bytes(a: &Answer) -> Vec<u8> {
    let mut out = vec![a.account];
    out.extend_from_slice(&a.item.to_le_bytes());
    out.extend_from_slice(&u32::try_from(a.text.len()).unwrap().to_le_bytes());
    out.extend_from_slice(a.text.as_bytes());
    out.push(u8::from(a.correct));
    out
}

fn take(b: &[u8], at: usize, n: usize) -> Result<&[u8], &'static str> {
    b.get(at..at + n).ok_or("answer truncated")
}

fn parse_answer(b: &[u8]) -> Result<Answer, &'static str> {
    let account = take(b, 0, 1)?[0];
    let item = u32::from_le_bytes(take(b, 1, 4)?.try_into().unwrap());
    let len = u32::from_le_bytes(take(b, 5, 4)?.try_into().unwrap()) as usize;
    let text = std::str::from_utf8(take(b, 9, len)?)
        .map_err(|_| "answer text is not UTF-8")?
        .to_owned();
    let correct = match take(b, 9 + len, 1)?[0] {
        0 => false,
        1 => true,
        _ => return Err("answer flag is neither 0 nor 1"),
    };
    if b.len() != 10 + len {
        return Err("bytes after the answer");
    }
    Ok(Answer {
        account,
        item,
        text,
        correct,
    })
}

impl PersistRecord for Answer {
    const FORMAT_ID: [u8; 32] = ANSWER_V1;
    fn encode_record(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&answer_bytes(self));
    }
    fn decode_record(bytes: &[u8]) -> Result<Self, &'static str> {
        parse_answer(bytes)
    }
}

/// The same fields under a later format identifier
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct AnswerV2(Answer);

impl PersistRecord for AnswerV2 {
    const FORMAT_ID: [u8; 32] = ANSWER_V2;
    fn encode_record(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&answer_bytes(&self.0));
    }
    fn decode_record(bytes: &[u8]) -> Result<Self, &'static str> {
        parse_answer(bytes).map(Self)
    }
}

fn answer(account: u8, item: u32, text: &str, correct: bool) -> Answer {
    Answer {
        account,
        item,
        text: text.to_owned(),
        correct,
    }
}

/// The header every stored value starts with: magic, format 3, this build's state identifier
fn header() -> Vec<u8> {
    let mut out = b"ASYN".to_vec();
    out.extend_from_slice(&3u16.to_le_bytes());
    out.extend_from_slice(&SYNC_STATE_SEMANTICS_ID);
    out
}

/// Tag 11 and the record body: format identifier, length, the record's bytes
fn record_body(id: &[u8; 32], payload: &[u8]) -> Vec<u8> {
    let mut out = vec![11u8];
    out.extend_from_slice(id);
    out.extend_from_slice(&u32::try_from(payload.len()).unwrap().to_le_bytes());
    out.extend_from_slice(payload);
    out
}

#[test]
fn a_set_of_records_with_text_round_trips_and_reencodes_to_the_same_bytes() {
    let mut set = OrSet::new();
    set.add(1, Record(answer(0, 7, "1/2", true)));
    set.add(2, Record(answer(1, 7, "１／２", false)));
    set.add(2, Record(answer(1, 8, "漢字", true)));
    set.add(3, Record(answer(0, 9, "", true)));
    set.remove(&Record(answer(0, 9, "", true)));
    let bytes = encode_state(&set);
    let back = decode_state::<OrSet<Record<Answer>>>(&bytes).unwrap();
    let values: Vec<_> = back.value.values().into_iter().cloned().collect();
    assert_eq!(
        values,
        vec![
            Record(answer(0, 7, "1/2", true)),
            Record(answer(1, 7, "１／２", false)),
            Record(answer(1, 8, "漢字", true)),
        ]
    );
    assert_eq!(encode_state(&back.value), bytes);
}

#[test]
fn a_record_is_laid_out_as_the_format_table_says() {
    let a = answer(1, 0x0102_0304, "ab", true);
    let mut expected = header();
    expected.extend_from_slice(&record_body(
        &ANSWER_V1,
        &[1, 4, 3, 2, 1, 2, 0, 0, 0, b'a', b'b', 1],
    ));
    assert_eq!(encode_state(&Record(a.clone())), expected);
    assert_eq!(
        decode_state::<Record<Answer>>(&expected).unwrap().value.0,
        a
    );
}

#[test]
fn a_record_inside_an_option_carries_its_tag_after_the_option_byte() {
    let a = answer(0, 1, "x", false);
    let mut expected = header();
    expected.extend_from_slice(&[8, 1]);
    expected.extend_from_slice(&record_body(&ANSWER_V1, &answer_bytes(&a)));
    assert_eq!(encode_state(&Some(Record(a))), expected);
}

#[test]
fn a_record_of_another_format_is_refused_naming_both_identifiers() {
    let bytes = encode_state(&Record(answer(0, 1, "x", true)));
    assert_eq!(
        decode_state::<Record<AnswerV2>>(&bytes),
        Err(PersistError::Semantics {
            format: 3,
            mismatch: SemanticsMismatch {
                stored: ANSWER_V1,
                expected: ANSWER_V2,
            },
        })
    );
}

#[test]
fn a_record_length_past_the_end_is_truncated() {
    let mut bytes = header();
    let mut body = record_body(&ANSWER_V1, &answer_bytes(&answer(0, 1, "x", true)));
    body.truncate(body.len() - 1);
    bytes.extend_from_slice(&body);
    assert_eq!(
        decode_state::<Record<Answer>>(&bytes),
        Err(PersistError::Truncated)
    );
}

#[test]
fn a_record_its_own_type_rejects_is_malformed_with_that_reason() {
    let mut payload = answer_bytes(&answer(0, 1, "x", true));
    *payload.last_mut().unwrap() = 2;
    let mut bytes = header();
    bytes.extend_from_slice(&record_body(&ANSWER_V1, &payload));
    assert_eq!(
        decode_state::<Record<Answer>>(&bytes),
        Err(PersistError::Malformed("answer flag is neither 0 nor 1"))
    );
}

/// A release without records reads tag 11 through the same tag check (`read_tagged`, unchanged
/// by this entry) as any other type's tag: it refuses the bytes with `WrongType`, never misreads them
#[test]
fn a_record_is_not_read_as_another_type() {
    let bytes = encode_state(&Record(answer(0, 1, "x", true)));
    assert_eq!(
        decode_state::<u64>(&bytes),
        Err(PersistError::WrongType {
            stored: 11,
            expected: 6,
        })
    );
    let in_set = encode_state(&{
        let mut set = OrSet::new();
        set.add(1, Record(answer(0, 1, "x", true)));
        set
    });
    assert_eq!(
        decode_state::<OrSet<u64>>(&in_set).err(),
        Some(PersistError::WrongType {
            stored: 11,
            expected: 6,
        })
    );
}

#[test]
fn earlier_encodings_are_unchanged() {
    let mut expected = header();
    expected.extend_from_slice(&[6, 7, 0, 0, 0, 0, 0, 0, 0]);
    assert_eq!(encode_state(&7u64), expected);

    let mut expected = header();
    expected.extend_from_slice(&[8, 1, 7, 1]);
    assert_eq!(encode_state(&Some(true)), expected);

    // one value 5 added by replica 2: count 1, tag and body of 5, its tag (2, 1),
    // the counters {2: 1}, no tombstones
    let mut set = OrSet::new();
    set.add(2, 5u64);
    let mut expected = header();
    expected.push(9);
    expected.extend_from_slice(&1u32.to_le_bytes());
    expected.push(6);
    expected.extend_from_slice(&5u64.to_le_bytes());
    expected.extend_from_slice(&1u32.to_le_bytes());
    expected.extend_from_slice(&2u64.to_le_bytes());
    expected.extend_from_slice(&1u64.to_le_bytes());
    expected.extend_from_slice(&1u32.to_le_bytes());
    expected.extend_from_slice(&2u64.to_le_bytes());
    expected.extend_from_slice(&1u64.to_le_bytes());
    expected.extend_from_slice(&0u32.to_le_bytes());
    assert_eq!(encode_state(&set), expected);
}

#[test]
fn the_identifiers_are_unchanged() {
    let hex = |b: &[u8; 32]| b.iter().map(|x| format!("{x:02x}")).collect::<String>();
    assert_eq!(
        hex(&SYNC_STATE_SEMANTICS_ID),
        "6ce6c185368472c231b06b98b8bde331382fbaa7098a912c305a8f14776c4849"
    );
    assert_eq!(
        hex(&SYNC_SEMANTICS_ID),
        "69c7d1eafcfff46d2f1f44b4489acdec1f6cbb6efe46f4d4cd648465b9d3ef3e"
    );
}
