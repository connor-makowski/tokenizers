use std::time::Duration;
use criterion::{Criterion, Throughput};
use std::hint::black_box;
use tokenizers::pre_tokenizers::functionalizer::Functionalizer;
use tokenizers::decoders::functionalizer::FunctionalizerDecoder;
use tokenizers::pre_tokenizers::metaspace::Metaspace;
use tokenizers::{PreTokenizedString, PreTokenizer, Decoder, OffsetReferential, OffsetType};

#[macro_use]
extern crate criterion;

fn pre_split_text(text: &str) -> Vec<String> {
    let metaspace = Metaspace::default();
    let mut result = Vec::new();
    for line in text.lines() {
        let mut pretokenized = PreTokenizedString::from(line);
        metaspace.pre_tokenize(&mut pretokenized).unwrap();
        let splits: Vec<String> = pretokenized
            .get_splits(OffsetReferential::Normalized, OffsetType::Byte)
            .into_iter()
            .map(|(s, _, _)| s.to_string())
            .collect();
        result.extend(splits);
        result.push("\n".to_string());
    }
    result
}

fn get_functionalizer_tokens(pre_split_tokens: &[String], functionalizer: &Functionalizer) -> Vec<String> {
    let mut result = Vec::new();
    for token_str in pre_split_tokens {
        let mut pretokenized = PreTokenizedString::from(token_str.as_str());
        functionalizer.pre_tokenize(&mut pretokenized).unwrap();
        let splits: Vec<String> = pretokenized
            .get_splits(OffsetReferential::Normalized, OffsetType::Byte)
            .into_iter()
            .map(|(s, _, _)| s.to_string())
            .collect();
        result.extend(splits);
    }
    result
}

pub fn bench_functionalizer(c: &mut Criterion) {
    let plain_txt = "This is a plain english sentence without any uppercase words beyond the first, and absolutely no diacritics or repeated characters.".repeat(100);
    let heavy_txt = "\
        class FunctionalizerPreTokenizer:\n\
            def __init__(self, capitalize=True, repeat=True, serialize=True):\n\
                self.capitalize = capitalize\n\
                self.repeat = repeat\n\
                self.serialize = serialize\n\
\n\
            def pre_tokenize(self, text):\n\
                # Repeated character patterns (3+ copies)\n\
                # E.g. dividers: ####### or ----------\n\
                # Whitespace indents: 4, 8, 12, 16 spaces\n\
                # Uppercase sequences: DECOMPOSER, PARADIGMSHIFT\n\
                # Diacritics/Accented: café, naïve, Héllo, München, résumé\n\
                # Multi-operator combinations:\n\
                #    CAFÉ (Acute serialize + capitalize)\n\
                #    ######hello (repeat + lowercase)\n\
                #    \n\
                pass\n\
    ".repeat(100);

    let functionalizer = Functionalizer::default();
    let decoder = FunctionalizerDecoder::default();

    // Split text with metaspace first to simulate standard pre-tokenization
    let plain_split = pre_split_text(&plain_txt);
    let heavy_split = pre_split_text(&heavy_txt);

    let mut group_pretok = c.benchmark_group("functionalizer-pre-tokenize");
    group_pretok.throughput(Throughput::Bytes(plain_txt.len() as u64));
    group_pretok.bench_function("plain", |b| {
        b.iter(|| {
            for token_str in &plain_split {
                let mut pretokenized = PreTokenizedString::from(black_box(token_str.as_str()));
                let _ = black_box(functionalizer.pre_tokenize(&mut pretokenized));
            }
        })
    });

    group_pretok.throughput(Throughput::Bytes(heavy_txt.len() as u64));
    group_pretok.bench_function("heavy", |b| {
        b.iter(|| {
            for token_str in &heavy_split {
                let mut pretokenized = PreTokenizedString::from(black_box(token_str.as_str()));
                let _ = black_box(functionalizer.pre_tokenize(&mut pretokenized));
            }
        })
    });
    group_pretok.finish();

    // Prepare token lists for decoding after Functionalizer transformation
    let plain_decomposed_tokens = get_functionalizer_tokens(&plain_split, &functionalizer);
    let heavy_decomposed_tokens = get_functionalizer_tokens(&heavy_split, &functionalizer);

    let mut group_decode = c.benchmark_group("functionalizer-decode");
    group_decode.throughput(Throughput::Bytes(plain_txt.len() as u64));
    group_decode.bench_function("plain", |b| {
        b.iter(|| {
            let _ = black_box(decoder.decode(black_box(plain_decomposed_tokens.clone())));
        })
    });

    group_decode.throughput(Throughput::Bytes(heavy_txt.len() as u64));
    group_decode.bench_function("heavy", |b| {
        b.iter(|| {
            let _ = black_box(decoder.decode(black_box(heavy_decomposed_tokens.clone())));
        })
    });
    group_decode.finish();
}

criterion_group!(
    name = functionalizer_benches;
    config = Criterion::default().sample_size(20).measurement_time(Duration::new(10, 0));
    targets = bench_functionalizer
);

criterion_main!(functionalizer_benches);
