//! Compare two bounded, same-turn ASR hypotheses. No retained audio or decoder state.
use pyo3::prelude::*;

type Block = (usize, usize, usize);
const MAX_CHARS: usize = 1024;
const MAX_CELLS: usize = 2_000_000;

// Match SequenceMatcher(None, a, b, autojunk=False), including the earliest
// left then earliest right tie break. Offsets are Unicode characters, not bytes.
// Bound both storage and work even for long repeated fragments.
fn blocks(a: &[char], b: &[char]) -> Option<Vec<Block>> {
    if a.len().max(b.len()) > MAX_CHARS {
        return None;
    }
    let mut work = MAX_CELLS;
    let mut stack = vec![(0, a.len(), 0, b.len())];
    let mut row = vec![0; b.len() + 1];
    let mut out = Vec::new();
    while let Some((lo, hi, start, stop)) = stack.pop() {
        work = work.checked_sub((hi - lo) * (stop - start))?;
        row[start..=stop].fill(0);
        let (mut x, mut y, mut size) = (lo, start, 0);
        for (i, &c) in a.iter().enumerate().take(hi).skip(lo) {
            for j in (start..stop).rev() {
                let run = if c == b[j] { row[j] + 1 } else { 0 };
                row[j + 1] = run;
                if run > size || (run > 0 && run == size && i + 1 == x + size) {
                    x = i + 1 - run;
                    y = j + 1 - run;
                    size = run;
                }
            }
        }
        if size == 0 {
            continue;
        }
        out.push((x, y, size));
        if lo < x && start < y {
            stack.push((lo, x, start, y));
        }
        if x + size < hi && y + size < stop {
            stack.push((x + size, hi, y + size, stop));
        }
    }
    out.sort_unstable();
    Some(out)
}

#[pyfunction]
pub fn hybrid_matches(left: &str, right: &str) -> Option<Vec<Block>> {
    if left.len().max(right.len()) > MAX_CHARS * 4 {
        return None;
    }
    let a: Vec<_> = left.chars().collect();
    let b: Vec<_> = right.chars().collect();
    blocks(&a, &b)
}

type Token = (String, i64, i64, f64);

struct Line {
    letters: Vec<char>,
    owners: Vec<usize>,
}

fn lex(text: &str) -> Vec<char> {
    text.chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect()
}

fn timeline(tokens: &[Token], text: &str, ms: i64) -> Option<Line> {
    if tokens.is_empty() || tokens.len() > MAX_CHARS || text.len() > MAX_CHARS * 4 {
        return None;
    }
    let mut letters = Vec::new();
    let mut owners = Vec::new();
    let (mut prev_start, mut prev_end) = (0, 0);
    for (index, (piece, start, end, p)) in tokens.iter().enumerate() {
        if piece.len() > MAX_CHARS * 4 {
            return None;
        }
        let part = lex(piece);
        if part.is_empty() {
            continue;
        }
        // Multiple tokens can belong to one frame. Neither edge can
        // move backwards or the returned speaker interval is incomplete.
        if *start < prev_start
            || *end < prev_end
            || end <= start
            || *end > ms + 160
            || !(0.0 < *p && *p <= 1.0)
            || letters.len() + part.len() > MAX_CHARS
        {
            return None;
        }
        (prev_start, prev_end) = (*start, *end);
        letters.extend(part);
        owners.resize(letters.len(), index);
    }
    if letters.is_empty() || letters != lex(text) {
        return None;
    }
    Some(Line { letters, owners })
}

// The short final read and the whole utterance end at the same point.
// Compare times relative to that edge: the peer may trim quiet pre-roll.
// A match confirms only that both decodes heard the same ending.
#[pyfunction]
pub fn hybrid_overlap(
    added: &str,
    full: &str,
    ms: i64,
    tail_ms: i64,
    overlap_ms: i64,
    tail: Vec<Token>,
    whole: Vec<Token>,
) -> bool {
    if !(400..=1200).contains(&tail_ms)
        || !(2_000..=22_000).contains(&ms)
        || !(80..=320).contains(&overlap_ms)
        || overlap_ms >= tail_ms
    {
        return false;
    }
    let (Some(short), Some(line)) = (timeline(&tail, added, tail_ms), timeline(&whole, full, ms))
    else {
        return false;
    };
    let n = short.letters.len();
    let start = line.letters.len().saturating_sub(n);
    if !(3..=6).contains(&n)
        || start < n
        || !short.letters.iter().all(|c| c.is_alphabetic())
        || line.letters[start..] != short.letters
        || line.letters[..start].ends_with(&short.letters)
        || line.owners[start - 1] == line.owners[start]
        || short.owners[0] == short.owners[n - 1]
        || line.owners[start] == line.owners[start + n - 1]
        || tail[short.owners[0]].1 >= overlap_ms
        || tail[short.owners[n - 1]].2 > overlap_ms + 320
    {
        return false;
    }
    // The start of a short window has less acoustic context. Permit up
    // to two frames there, but require the last edge within a single frame.
    let tail_end = tail_ms - tail[short.owners[n - 1]].2;
    let full_end = ms - whole[line.owners[start + n - 1]].2;
    if tail_end < 0 || full_end < 0 || (tail_end - full_end).abs() > 80 {
        return false;
    }
    for (a, b) in short.owners.iter().zip(&line.owners[start..]) {
        let (_, first, last, p) = tail[*a];
        let (_, x, y, q) = whole[*b];
        if p < 0.90
            || q < 0.90
            || (ms - x - (tail_ms - first)).abs() > 160
            || (ms - y - (tail_ms - last)).abs() > 160
        {
            return false;
        }
    }
    true
}

// Corroborate a disputed word using a second read of the same audio at the
// ordinary decoder's cut. Return a time interval, never a replacement string.
#[pyfunction]
pub fn hybrid_witness(
    full: &str,
    stable: &str,
    sample: &str,
    word: &str,
    bounds: (i64, i64, i64),
    whole: Vec<Token>,
    clip: Vec<Token>,
) -> Option<(i64, i64)> {
    let (ms, cut, half) = bounds;
    if !(2_000..=22_000).contains(&ms)
        || !(1_000..=2_000).contains(&half)
        || !(half..=ms - half).contains(&cut)
        || word.len() > 128
        || stable.len() > full.len()
        || !full.starts_with(stable)
    {
        return None;
    }
    let line = timeline(&whole, full, ms)?;
    let part = timeline(&clip, sample, half * 2)?;
    let focus = lex(word);
    if !(3..=32).contains(&focus.len()) || !focus.iter().all(|c| c.is_alphabetic()) {
        return None;
    }
    let unique = |haystack: &[char], needle: &[char]| {
        let mut matches = haystack
            .windows(needle.len())
            .enumerate()
            .filter(|(_, window)| *window == needle);
        let (pos, _) = matches.next()?;
        matches.next().is_none().then_some(pos)
    };
    let offset = unique(&line.letters, &part.letters)?;
    let start = unique(&line.letters, &focus)?;
    let stop = start + focus.len();
    if start < offset + 4 || stop + 3 > offset + part.letters.len() || stop + 3 > lex(stable).len()
    {
        return None;
    }
    let local = (start - offset)..(stop - offset);
    let a = &line.owners[start..stop];
    let b = &part.owners[local];
    let first = whole[a[0]].1;
    let end = whole[*a.last()?].2;
    let base = cut - half;
    if a.first() == a.last()
        || b.first() == b.last()
        || (first - cut).abs() > 320
        || !(80..=1_120).contains(&(end - first))
        || end > cut + 1_120
        || (end - base - clip[*b.last()?].2).abs() > 80
    {
        return None;
    }
    for (&i, &j) in a.iter().zip(b) {
        let (_, left, right, p) = whole[i];
        let (_, x, y, q) = clip[j];
        if p < 0.90 || q < 0.90 || (left - base - x).abs() > 160 || (right - base - y).abs() > 160 {
            return None;
        }
    }
    Some((first, end))
}

// A verified omission must not import another missing word elsewhere in the
// turn. Ignore a one-character boundary shift, but not a second gap ("no").
// The matching suffix is checked before this call, so there is no open tail.
fn single_gap(matches: &[Block], lo: usize, hi: usize) -> bool {
    let (mut x, mut y) = (0, 0);
    for &(a, b, n) in matches {
        let inside = a.min(hi).saturating_sub(x.max(lo));
        if (a - x - inside).abs_diff(b - y) > 1 {
            return false;
        }
        (x, y) = (a + n, b + n);
    }
    true
}

// Resolve a normalized character position to a safe boundary in the original
// UTF-8 text. Refuse to cut inside a character whose lowercase form expands.
fn edge(text: &str, pos: usize) -> Option<(&str, &str, &str)> {
    let (mut count, mut end) = (0, 0);
    for (at, c) in text.char_indices().filter(|(_, c)| c.is_alphanumeric()) {
        if count == pos {
            return Some((&text[..end], &text[end..at], &text[at..]));
        }
        count += c.to_lowercase().count();
        end = at + c.len_utf8();
    }
    None
}

// A gap never authorizes undoing a correction elsewhere. If there was a
// disagreement earlier, retain the ordinary reading up to an agreed word.
// Only a complete last sentence may follow it, including its original stop.
fn last_sentence(
    stream: &str,
    full: &str,
    stable: &str,
    lo: usize,
    i: usize,
    j: usize,
) -> Option<String> {
    let (left, stop, _) = edge(stream, lo)?;
    let (prefix, sep, suffix) = edge(full, j)?;
    let (before, space, tail) = edge(stream, i)?;
    let word = |c: char| !c.is_alphanumeric();
    let anchor = left.rsplit(word).next()?;
    let closing = ['.', '?', '!', '。', '？', '！'];
    if !matches!(stop, ". " | "? " | "! " | "。" | "？" | "！")
        || !(sep == stop || sep == " " || sep.is_empty() && stop.ends_with(['。', '？', '！']))
        || !(space == " " || space.is_empty() && stop.ends_with(['。', '？', '！']))
        || !stable.starts_with(before)
        || anchor.chars().count() < 4
        || !anchor.chars().all(char::is_alphabetic)
        || prefix.rsplit(word).next()? != anchor
        || !tail.ends_with(closing)
        || tail.trim_end_matches(closing) != suffix.trim_end_matches(closing)
        || stream[left.len() + stop.len()..]
            .trim_end_matches(closing)
            .contains(closing)
    {
        return None;
    }
    Some(format!("{}{}", prefix, &stream[left.len()..]))
}

// A short, known polarity change is a veto on replacing the stream, never a
// licence to insert text. Python proves the exact surface edit. Offsets refer
// to Unicode characters in that original text, before removing punctuation.
#[pyfunction]
pub fn hybrid_protected(
    stream: &str,
    full: &str,
    stable: &str,
    ms: i64,
    first: Vec<Token>,
    second: Vec<Token>,
    span: (usize, usize),
) -> Option<(i64, i64)> {
    if !(1..=22_000).contains(&ms)
        || stable.is_empty()
        || stable.len() > MAX_CHARS * 4
        || span.0 >= span.1
        || span.1 > MAX_CHARS * 4
    {
        return None;
    }
    let a = timeline(&first, stream, ms)?;
    let b = timeline(&second, full, ms)?;
    if span.1 > stream.chars().count() {
        return None;
    }
    let offset = |n| {
        stream
            .chars()
            .take(n)
            .filter(|c| c.is_alphanumeric())
            .flat_map(char::to_lowercase)
            .count()
    };
    let (lo, hi) = (offset(span.0), offset(span.1));
    let tail = a.letters.len().checked_sub(hi)?;
    let end_b = b.letters.len().checked_sub(tail)?;
    let known = lex(stable);
    if lo < 3
        || hi <= lo
        || end_b < lo
        || end_b >= hi
        || (tail < 3 && !(tail == 0 && end_b > lo && lo >= 6))
        || a.letters[..lo] != b.letters[..lo]
        || a.letters[hi..] != b.letters[end_b..]
        || known.len() < hi + tail.min(2)
        || !a.letters.starts_with(&known)
    {
        return None;
    }
    let left = a.owners[lo];
    let right = a.owners[hi - 1];
    let (start, end) = (first[left].1, first[right].2);
    let prev = second[b.owners[lo - 1]].2;
    if left == a.owners[lo - 1]
        || !(80..=2000).contains(&(end - start))
        || (first[a.owners[lo - 1]].2 - prev).abs() > 160
        || prev > start + 80
        || a.owners[lo..hi].iter().any(|&k| first[k].3 < 0.95)
    {
        return None;
    }
    if tail > 0 {
        let next = second[b.owners[end_b]].1;
        if a.owners[hi] == right
            || next < end - 80
            || (first[a.owners[hi]].1 - next).abs() > 160
            || (end_b == lo && next - prev < 80)
        {
            return None;
        }
    }
    if end_b > lo {
        // A changed inflection must describe the same frames in both readings.
        let (u, v) = (b.owners[lo], b.owners[end_b - 1]);
        if u == b.owners[lo - 1]
            || tail > 0 && v == b.owners[end_b]
            || (second[u].1 - start).abs() > 160
            || (second[v].2 - end).abs() > 160
        {
            return None;
        }
    }
    Some((start, end))
}

// Return the time evidence and a reading, without voting on individual words.
// The caller retains all speaker, language and fact checks.
#[pyfunction]
pub fn hybrid_gap(
    stream: &str,
    full: &str,
    stable: &str,
    ms: i64,
    first: Vec<Token>,
    second: Vec<Token>,
) -> Option<(i64, i64, String)> {
    if !(1..=22_000).contains(&ms) || stable.is_empty() || stable.len() > MAX_CHARS * 4 {
        return None;
    }
    let a = timeline(&first, stream, ms)?;
    let b = timeline(&second, full, ms)?;
    let known = lex(stable);
    if !a.letters.starts_with(&known) || a.letters.len() < b.letters.len() + 6 {
        return None;
    }
    let matches = blocks(&a.letters, &b.letters)?;
    let &(i, j, n) = matches.last()?;
    let shared: usize = matches.iter().map(|m| m.2).sum();
    if i + n != a.letters.len()
        || j + n != b.letters.len()
        || n < 3
        || b.letters.len() - shared > (b.letters.len() / 10).min(8)
    {
        return None;
    }
    // An identical letter on both sides can shift a purely textual match
    // into the middle of a word. Locate gaps in time, then verify both edges.
    let mut lo = 0;
    for j in 0..b.letters.len() {
        if j > 0 && b.owners[j - 1] == b.owners[j] {
            continue;
        }
        let prev = if j == 0 { 0 } else { second[b.owners[j - 1]].2 };
        let next = second[b.owners[j]].1;
        if next - prev < 160 {
            continue;
        }
        let midpoint = |pos: usize| {
            let t = &first[a.owners[pos]];
            (t.1 + t.2) / 2
        };
        while lo < a.owners.len() && midpoint(lo) < prev {
            lo += 1;
        }
        let mut i = lo;
        while i < a.owners.len() && midpoint(i) < next {
            i += 1;
        }
        if i < lo + 6
            || i + 2 > known.len()
            || i + 3 > a.letters.len()
            || j + 3 > b.letters.len()
            || lo.min(3) != j.min(3)
            || a.letters[lo.saturating_sub(3)..lo] != b.letters[j.saturating_sub(3)..j]
            || a.letters[i..] != b.letters[j..]
        {
            continue;
        }
        let piece = &a.letters[lo..i];
        if !piece.iter().all(|c| c.is_alphabetic())
            || a.letters
                .windows(piece.len())
                .filter(|w| *w == piece)
                .count()
                != 1
            || b.letters.windows(piece.len()).any(|w| w == piece)
            || !single_gap(&matches, lo, i)
        {
            continue;
        }
        let (left, right) = (a.owners[lo], a.owners[i - 1]);
        if right <= left || (lo > 0 && a.owners[lo - 1] == left) || a.owners[i] == right {
            continue;
        }
        let (start, end) = (first[left].1, first[right].2);
        if !(320..=3000).contains(&(end - start))
            || prev > start + 80
            || next < end - 80
            || (first[a.owners[i]].1 - next).abs() > 160
            || (lo > 0 && (first[a.owners[lo - 1]].2 - prev).abs() > 160)
        {
            continue;
        }
        let ids = &a.owners[lo..i];
        if ids.iter().all(|&k| first[k].3 >= 0.90)
            && ids.iter().map(|&k| first[k].3).sum::<f64>() >= 0.95 * ids.len() as f64
        {
            let reading = if a.letters[..lo] == b.letters[..j] {
                stream.to_owned()
            } else {
                last_sentence(stream, full, stable, lo, i, j)?
            };
            return Some((start, end, reading));
        }
    }
    None
}

// The CPU stream stops early to leave room for the ordinary decoder. Align
// the last stable token by time, then apply the same omission test to the
// shared, bit-identical prefix. No tentative letter can enter the result.
// The return value keeps the original case and punctuation of the full read.
#[pyfunction]
pub fn hybrid_prefix_gap(
    stream: &str,
    stable: &str,
    full: &str,
    seen_ms: i64,
    full_ms: i64,
    first: Vec<Token>,
    second: Vec<Token>,
) -> Option<String> {
    if !(1..=22_000).contains(&full_ms)
        || !(1..=full_ms).contains(&seen_ms)
        || !stream.starts_with(stable)
    {
        return None;
    }
    let a = timeline(&first, stream, seen_ms)?;
    let b = timeline(&second, full, full_ms)?;
    let n = lex(stable).len();
    if n < 10 || b.letters.starts_with(&a.letters[..n]) {
        return None;
    }
    let last = a.owners[n - 1];
    if a.owners.get(n) == Some(&last) {
        return None; // unstable end of a token
    }
    let at = first[last].2;
    let mut anchors = (4..=b.letters.len().min(n - 6)).filter(|&k| {
        let idx = b.owners[k - 1];
        b.owners.get(k) != Some(&idx)
            && (at - second[idx].2).abs() <= 160
            && a.letters[n - 4..n] == b.letters[k - 4..k]
    });
    let k = anchors.next()?;
    if anchors.next().is_some() {
        return None;
    }
    let left: String = a.letters[..n].iter().collect();
    let right: String = b.letters[..k].iter().collect();
    let (start, stop, _) = hybrid_gap(
        &left,
        &right,
        &left,
        seen_ms,
        first[..=last].to_vec(),
        second[..=b.owners[k - 1]].to_vec(),
    )?;
    let pos = a.owners.iter().position(|&o| first[o].1 == start)?;
    let end = pos + (n - k);
    if pos >= k
        || first[a.owners[end - 1]].2 != stop
        || a.letters[..pos] != b.letters[..pos]
        || a.letters[end..n] != b.letters[pos..k]
    {
        return None;
    }
    let (before, sep, _) = edge(stream, pos)?;
    let (added, last_sep, _) = edge(stream, end)?;
    let (original, next, _) = edge(full, pos)?;
    let piece = &added[before.len() + sep.len()..];
    // Don't join Latin-script words or import punctuation and numbers.
    let spaced = (pos == 0 || sep == " ") && last_sep == " ";
    let adjacent = sep.is_empty()
        && last_sep.is_empty()
        && piece
            .chars()
            .all(|c| matches!(c, 'ぁ'..='ヿ' | '㐀'..='鿿'));
    if sep != next || !(spaced || adjacent) || !piece.chars().all(|c| c.is_alphabetic() || c == ' ')
    {
        return None;
    }
    let cut = original.len() + next.len();
    Some(format!(
        "{}{}{}{}",
        &full[..cut],
        piece,
        last_sep,
        &full[cut..]
    ))
}
