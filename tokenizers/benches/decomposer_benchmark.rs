use std::time::Duration;
use criterion::{Criterion, Throughput};
use std::hint::black_box;
use tokenizers::pre_tokenizers::decomposer::Decomposer;
use tokenizers::decoders::decomposer::DecomposerDecoder;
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

fn get_decomposer_tokens(pre_split_tokens: &[String], decomposer: &Decomposer) -> Vec<String> {
    let mut result = Vec::new();
    for token_str in pre_split_tokens {
        let mut pretokenized = PreTokenizedString::from(token_str.as_str());
        decomposer.pre_tokenize(&mut pretokenized).unwrap();
        let splits: Vec<String> = pretokenized
            .get_splits(OffsetReferential::Normalized, OffsetType::Byte)
            .into_iter()
            .map(|(s, _, _)| s.to_string())
            .collect();
        result.extend(splits);
    }
    result
}

pub fn bench_decomposer(c: &mut Criterion) {
    let plain_txt = "This is a plain english sentence without any uppercase words beyond the first, and absolutely no diacritics or repeated characters.".repeat(100);
    let heavy_txt = "\
        class DecomposerPreTokenizer:\n\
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

    let decomposer = Decomposer::default();
    let decoder = DecomposerDecoder::default();

    // Split text with metaspace first to simulate standard pre-tokenization
    let plain_split = pre_split_text(&plain_txt);
    let heavy_split = pre_split_text(&heavy_txt);

    let mut group_pretok = c.benchmark_group("decomposer-pre-tokenize");
    group_pretok.throughput(Throughput::Bytes(plain_txt.len() as u64));
    group_pretok.bench_function("plain", |b| {
        b.iter(|| {
            for token_str in &plain_split {
                let mut pretokenized = PreTokenizedString::from(black_box(token_str.as_str()));
                let _ = black_box(decomposer.pre_tokenize(&mut pretokenized));
            }
        })
    });

    group_pretok.throughput(Throughput::Bytes(heavy_txt.len() as u64));
    group_pretok.bench_function("heavy", |b| {
        b.iter(|| {
            for token_str in &heavy_split {
                let mut pretokenized = PreTokenizedString::from(black_box(token_str.as_str()));
                let _ = black_box(decomposer.pre_tokenize(&mut pretokenized));
            }
        })
    });
    group_pretok.finish();

    // Prepare token lists for decoding after Decomposer transformation
    let plain_decomposed_tokens = get_decomposer_tokens(&plain_split, &decomposer);
    let heavy_decomposed_tokens = get_decomposer_tokens(&heavy_split, &decomposer);

    let mut group_decode = c.benchmark_group("decomposer-decode");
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
    name = decomposer_benches;
    config = Criterion::default().sample_size(20).measurement_time(Duration::new(10, 0));
    targets = bench_decomposer
);

criterion_main!(decomposer_benches);
