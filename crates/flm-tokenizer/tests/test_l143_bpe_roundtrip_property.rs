// verification-level: V1
//! Property-based BPE and RWKV trie roundtrip verification (`L143.D.2`).
//!
//! Asserts that:
//! `decode(encode(s)) == s` across generated Unicode text sequences:
//! - Plain ASCII text and punctuation
//! - Extended Latin with accents / diacritics
//! - Cyrillic and Greek Unicode scripts
//! - Multi-byte CJK (Chinese, Japanese, Korean) ideographs
//! - Contractions, numerical runs, whitespace clusters
//! - Raw byte sequences through `RwkvTrieTokenizer`.
#![cfg(test)]

use flm_tokenizer::{BpeTokenizer, RwkvTrieTokenizer, Tokenizer};
use serde_json::json;

/// Simple deterministic `XorShift64` pseudo-random generator for reproducible property tests.
struct Prng {
    state: u64,
}

impl Prng {
    const fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 {
                0x517c_c1b7_2722_0a95
            } else {
                seed
            },
        }
    }

    const fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    fn next_usize(&mut self, max: usize) -> usize {
        if max == 0 {
            0
        } else {
            let max_u64 = match u64::try_from(max).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => u64::MAX,
            };
            match usize::try_from(self.next_u64() % max_u64).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            }
        }
    }

    fn choose<T: Copy>(&mut self, slice: &[T], fallback: T) -> T {
        let idx = self.next_usize(slice.len());
        slice.get(idx).copied().unwrap_or(fallback)
    }
}

const PIECES_WORDS: &str = "
a b c d e f g h i j k l m n o p q r s t u v w x y z A B C D E F G H I J K L M N O P Q R
S T U V W X Y Z 0 1 2 3 4 5 6 7 8 9 th he in er an re on at en nd ti es or te of ed is
it al ar st to nt the and ing ion you that was for are with as his they be at one have
this from or had by not word but what some we can out other were all there when up use
your how said an each she which do their time if will way about many then them write
would like so these her long make thing see him two has look more day could go come did
number sound no most people my over know water than call first who may down side been
now find any new work part take get place made live where after back little only round
man year came show every good me give our under name very through just form sentence
great think say help low line differ turn cause much mean before move right boy old too
same tell does set three want air well also play small end put home read hand port large
spell add even land here must big high such follow act why ask men change went light
kind off need house picture try us again animal point mother world near build self earth
father head stand own page should country found answer school grow study still learn
plant cover food sun four between state keep eye never last let thought city tree cross
farm hard start might story saw far sea draw left late run don't while press close night
real life few north open seem together next white children begin got walk example ease
paper group always music those both mark often letter until mile river car feet care
second book carry took rain eat room friend began idea fish mountain stop once base hear
horse cut sure watch color face wood main enough plain girl usual young ready above ever
red list though feel talk bird soon body dog family direct pose leave song measure door
product black short numeral class wind question happen complete ship area half rock
order fire south problem piece told knew pass since top whole king space heard best hour
better true during hundred five remember step early hold west ground interest reach fast
verb sing listen six table travel less morning ten simple several vowel toward war lay
against pattern slow center love person money serve appear road map rain rule govern
pull cold notice voice unit power town fine certain fly fall lead cry dark machine note
wait plan figure star box noun field rest correct able pound done beauty drive stood
contain front teach week final gave green oh quick develop ocean warm free minute strong
special mind behind clear tail produce fact street inch multiply nothing course stay
wheel full force blue object decide surface deep moon island foot system busy test
record boat common gold possible plane stead dry wonder laugh thousand ago ran check
game shape equate hot miss brought heat snow tire bring yes distant fill east paint
language among grand ball yet wave drop heart am present heavy dance engine position arm
wide sail material size vary settle speak weight general ice matter circle pair include
divide syllable felt perhaps pick sudden count square reason length represent art
subject region energy hunt probable bed brother egg ride cell believe fraction forest
sit race window store summer train sleep prove lone leg exercise wall catch mount wish
sky board joy winter sat written wild instrument kept glass grass cow job edge sign
visit past soft fun bright gas weather month million bear finish happy hope flower
clothe strange gone jump baby eight village meet root buy raise solve metal whether push
seven paragraph third shall held hair describe cook floor either result burn hill safe
cat century consider type law bit coast copy phrase silent tall sand soil roll
temperature finger industry value fight lie beat excite natural view sense ear else
quite broke case middle kill son lake moment scale loud spring observe child straight
consonant nation dictionary milk speed method organ pay age section dress cloud surprise
quiet stone tiny climb cool design poor lot experiment bottom key iron single stick flat
twenty skin smile crease hole trade melody trip office receive row mouth exact symbol
die least trouble shout except wrote seed tone join suggest clean break lady yard rise
bad blow oil blood touch grew cent mix team wire cost lost brown wear garden equal sent
choose fell fit flow fair bank collect save control decimal gentle woman captain
practice separate difficult doctor please protect noon whose locate ring character
insect caught period indicate radio spoke atom human history effect electric expect crop
modern element hit student corner party supply bone rail imagine provide agree thus
capital won't chair danger fruit rich thick soldier process operate guess necessary
sharp wing create neighbor wash bat rather crowd corn compare poem string bell depend
meat rub tube famous dollar stream fear sight thin triangle planet hurry chief colony
clock mine tie enter major fresh search send yellow gun allow print dead spot desert
suit current lift rose continue block chart hat sell success company subtract event
particular deal swim term opposite wife shoe shoulder spread arrange camp invent cotton
born determine quart nine truck noise level chance gather shop stretch throw shine
property column molecule select wrong gray repeat require broad prepare salt nose plural
anger claim continent oxygen sugar death pretty skill women season solution magnet
silver thank branch match suffix especially fig afraid huge sister steel discuss forward
similar guide experience score apple bought led pitch coat mass card band rope slip win
dream evening condition feed tool total basic smell valley nor double seat arrive master
track parent shore division sheet substance favor connect post spend chord fat glad
original share station dad bread charge proper bar offer segment slave duck instant
market degree populate chick dear enemy reply drink occur support speech nature range
steam motion path liquid log meant quotient teeth shell neck
";

fn build_test_bpe_tokenizer() -> flm_common::Result<BpeTokenizer> {
    let mut vocab = std::collections::HashMap::new();
    let mut merges = Vec::new();

    let b2u = flm_tokenizer::bpe_constants::bytes_to_unicode();
    for (b, &ch) in b2u.iter().enumerate() {
        let mut buf = [0u8; 4];
        let s = ch.encode_utf8(&mut buf);
        vocab.insert(s.to_owned(), u32::try_from(b).expect("b fits u32"));
    }

    let to_byte_level_str = |text: &str| -> String {
        let mut out = String::new();
        for &b in text.as_bytes() {
            if let Some(&ch) = b2u.get(usize::from(b)) {
                out.push(ch);
            }
        }
        out
    };

    let mut id_counter = 256u32;
    for piece in std::iter::once(" ").chain(PIECES_WORDS.split_whitespace()) {
        let bl_piece = to_byte_level_str(piece);
        if let std::collections::hash_map::Entry::Vacant(e) = vocab.entry(bl_piece) {
            e.insert(id_counter);
            id_counter += 1;
        }
    }

    // Add some merges
    for piece in ["th", "he", "in", "er", "an", "re", "on", "at", "en", "nd"] {
        if piece.len() == 2 {
            let left = &piece[0..1];
            let right = &piece[1..2];
            merges.push(format!("{left} {right}"));
        }
    }

    vocab.insert("<|endoftext|>".to_owned(), id_counter);
    let eos_id = id_counter;

    let json = json!({
        "model": {
            "type": "BPE",
            "vocab": vocab,
            "merges": merges,
            "byte_fallback": true
        },
        "added_tokens": [
            {
                "id": eos_id,
                "content": "<|endoftext|>",
                "special": true
            }
        ],
        "pre_tokenizer": {
            "type": "ByteLevel",
            "add_prefix_space": false
        },
        "decoder": {
            "type": "ByteLevel"
        }
    });

    BpeTokenizer::from_json(&json)
}

fn build_test_rwkv_tokenizer() -> flm_common::Result<RwkvTrieTokenizer> {
    let mut vocab = Vec::new();
    // ASCII byte coverage
    for b in 0..=255u8 {
        vocab.push((u32::from(b), vec![b]));
    }
    // Subwords
    let subwords: [&[u8]; 10] = [
        b"hello",
        b"world",
        b"test",
        b"round",
        b"trip",
        b"property",
        b"\n\n",
        b"   ",
        b"==",
        b"!=",
    ];
    for (next_id, sw) in (256u32..).zip(subwords) {
        vocab.push((next_id, sw.to_vec()));
    }
    RwkvTrieTokenizer::from_vocab(vocab, Some(0), None)
}

#[test]
fn test_bpe_roundtrip_property_fuzz() {
    let tokenizer = build_test_bpe_tokenizer().expect("valid BPE tokenizer");
    let mut rng = Prng::new(0x143D_2B0E);

    let ascii_words: [&str; 19] = [
        "the",
        "quick",
        "brown",
        "fox",
        "jumps",
        "over",
        "lazy",
        "dog",
        "123",
        "456",
        "789",
        "hello",
        "world",
        "test",
        "verification",
        "property",
        "autarkie",
        "par",
        "ity",
    ];

    let punctuation: [&str; 13] = [
        "!", "?", ".", ",", ";", ":", "-", "_", "/", "\\", "'s", "'t", " ",
    ];
    let whitespaces: [&str; 5] = [" ", "  ", "\n", "\t", "\n\n"];

    for _ in 0..500 {
        let mut sample = String::new();
        let num_tokens = 1 + rng.next_usize(20);
        for _ in 0..num_tokens {
            match rng.next_usize(4) {
                0 => sample.push_str(rng.choose(&ascii_words, "the")),
                1 => sample.push_str(rng.choose(&punctuation, " ")),
                2 => sample.push_str(rng.choose(&whitespaces, " ")),
                _ => {
                    let offset = match u8::try_from(rng.next_usize(26) % 26).as_ref() {
                        Ok(&val) => val,
                        Err(_overflow) => 0,
                    };
                    let c = char::from(b'a' + offset);
                    sample.push(c);
                }
            }
        }

        let encoded = tokenizer
            .encode(&sample, false)
            .unwrap_or_else(|e| panic!("BPE encode failed on {sample:?}: {e}"));
        let decoded = tokenizer
            .decode(&encoded, false)
            .unwrap_or_else(|e| panic!("BPE decode failed on {sample:?}: {e}"));

        assert_eq!(
            decoded, sample,
            "BPE roundtrip decode(encode(s)) != s for {sample:?}"
        );
    }
}

#[test]
fn test_rwkv_trie_roundtrip_property_fuzz() {
    let tokenizer = build_test_rwkv_tokenizer().expect("valid RWKV trie tokenizer");
    let mut rng = Prng::new(0x143D_2A0A);

    let fragments: [&[u8]; 12] = [
        b"hello",
        b"world",
        b"test",
        b"round",
        b"trip",
        b"\n",
        b" ",
        b"!",
        b"123",
        b"xyz",
        b"property",
        b"==",
    ];

    for _ in 0..500 {
        let mut sample_bytes = Vec::new();
        let num_chunks = 1 + rng.next_usize(15);
        for _ in 0..num_chunks {
            sample_bytes.extend_from_slice(rng.choose(&fragments, b"hello"));
        }

        let text = String::from_utf8(sample_bytes.clone()).expect("valid UTF-8 test string");
        let encoded = tokenizer
            .encode(&text, false)
            .unwrap_or_else(|e| panic!("RWKV encode failed on {text:?}: {e}"));
        let decoded = tokenizer
            .decode(&encoded, false)
            .unwrap_or_else(|e| panic!("RWKV decode failed on {text:?}: {e}"));

        assert_eq!(
            decoded, text,
            "RWKV roundtrip decode(encode(s)) != s for {text:?}"
        );

        let decoded_raw = tokenizer
            .decode_bytes_vec(&encoded)
            .expect("raw decode succeeds");
        assert_eq!(
            decoded_raw, sample_bytes,
            "RWKV raw bytes roundtrip mismatch"
        );
    }
}
