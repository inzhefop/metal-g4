#include "model/tokenizer.h"

#include <algorithm>
#include <queue>

#include "util/common.h"
#include "util/json.h"

namespace g4 {

static const char kSpace[] = "\xE2\x96\x81";  // U+2581 '▁'

static void put32(std::string& b, uint32_t v) { b.append((const char*)&v, 4); }

std::string Tokenizer::build_blob(const std::string& text) {
  Json t = Json::parse(text);
  const Json& m = t["model"];
  G4_CHECK(m["type"].str() == "BPE", "tokenizer: model type %s unsupported", m["type"].str().c_str());
  G4_CHECK(m.has("byte_fallback") && m["byte_fallback"].boolean(), "tokenizer: expected byte_fallback");
  // Guard the assumptions encode() relies on, so a finetune with a different tokenizer fails loudly.
  const Json& norm = t["normalizer"];
  G4_CHECK(norm.str_or("type", "") == "Replace" && norm["content"].str() == kSpace,
           "tokenizer: unexpected normalizer");

  const Json& vocab = m["vocab"];
  std::vector<std::string> strs(vocab.size());
  std::vector<uint8_t> kind(vocab.size(), 0);
  std::unordered_map<std::string, int> lookup;
  for (auto& [s, id] : vocab.obj()) {
    int i = (int)id.i64();
    G4_CHECK(i >= 0 && i < (int)strs.size(), "tokenizer: id out of range");
    strs[i] = s;
    lookup[s] = i;
    if (s.size() == 6 && s.compare(0, 3, "<0x") == 0 && s[5] == '>') kind[i] = 1;
  }
  for (auto& a : t["added_tokens"].arr()) {
    int i = (int)a["id"].i64();
    if (i >= (int)strs.size()) continue;
    G4_CHECK(strs[i] == a["content"].str(), "tokenizer: added token mismatch");
    kind[i] = 2;
  }

  std::string blob;
  put32(blob, (uint32_t)strs.size());
  for (size_t i = 0; i < strs.size(); ++i) {
    blob += (char)kind[i];
    uint16_t len = (uint16_t)strs[i].size();
    blob.append((const char*)&len, 2);
    blob += strs[i];
  }
  const Json& merges = m["merges"];
  std::string mb;
  uint32_t n = 0;
  for (auto& mg : merges.arr()) {
    std::string a, b;
    if (mg.is_array()) {
      a = mg[0].str();
      b = mg[1].str();
    } else {
      const std::string& s = mg.str();
      size_t sp = s.find(' ');
      a = s.substr(0, sp);
      b = s.substr(sp + 1);
    }
    auto ia = lookup.find(a), ib = lookup.find(b), ir = lookup.find(a + b);
    if (ia == lookup.end() || ib == lookup.end() || ir == lookup.end()) continue;  // unreachable merge
    put32(mb, ia->second);
    put32(mb, ib->second);
    put32(mb, ir->second);
    ++n;
  }
  put32(blob, n);
  blob += mb;
  return blob;
}

void Tokenizer::load_blob(const uint8_t* p, size_t len) {
  const uint8_t* end = p + len;
  auto rd32 = [&]() {
    G4_CHECK(p + 4 <= end, "tokenizer blob truncated");
    uint32_t v;
    memcpy(&v, p, 4);
    p += 4;
    return v;
  };
  uint32_t nv = rd32();
  vocab_.resize(nv);
  kind_.resize(nv);
  byte_tok_.assign(256, -1);
  for (uint32_t i = 0; i < nv; ++i) {
    G4_CHECK(p + 3 <= end, "tokenizer blob truncated");
    kind_[i] = *p++;
    uint16_t l;
    memcpy(&l, p, 2);
    p += 2;
    vocab_[i].assign((const char*)p, l);
    p += l;
    lookup_.emplace(vocab_[i], (int)i);
    if (kind_[i] == 1) byte_tok_[std::stoi(vocab_[i].substr(3, 2), nullptr, 16)] = (int)i;
    if (kind_[i] == 2) specials_.push_back((int)i);
  }
  std::sort(specials_.begin(), specials_.end(),
            [&](int a, int b) { return vocab_[a].size() > vocab_[b].size(); });
  uint32_t nm = rd32();
  merges_.reserve(nm * 2);
  for (uint32_t r = 0; r < nm; ++r) {
    uint32_t a = rd32(), b = rd32(), res = rd32();
    merges_.emplace(((uint64_t)a << 32) | b, Merge{r, res});  // emplace keeps the first (lowest rank)
  }
}

int Tokenizer::token_id(std::string_view s) const {
  auto it = lookup_.find(std::string(s));
  return it == lookup_.end() ? -1 : it->second;
}

void Tokenizer::bpe(std::string_view raw, std::vector<int>& out) const {
  // Normalize: ' ' -> '▁'.
  std::string s;
  s.reserve(raw.size() * 2);
  for (char c : raw) {
    if (c == ' ') s += kSpace;
    else s += c;
  }

  struct Sym {
    int id, prev, next;
  };
  std::vector<Sym> sy;
  sy.reserve(s.size());
  for (size_t i = 0; i < s.size();) {
    unsigned char c = s[i];
    size_t n = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
    n = std::min(n, s.size() - i);
    auto it = lookup_.find(std::string(s.substr(i, n)));
    if (it != lookup_.end()) {
      sy.push_back({it->second, (int)sy.size() - 1, (int)sy.size() + 1});
    } else {
      for (size_t k = 0; k < n; ++k)
        sy.push_back({byte_tok_[(unsigned char)s[i + k]], (int)sy.size() - 1, (int)sy.size() + 1});
    }
    i += n;
  }
  if (sy.empty()) return;
  sy.back().next = -1;

  // (rank, left index) min-heap; entries validated lazily on pop.
  struct Cand {
    uint32_t rank;
    int left, lid, rid;
    bool operator>(const Cand& o) const { return rank != o.rank ? rank > o.rank : left > o.left; }
  };
  std::priority_queue<Cand, std::vector<Cand>, std::greater<Cand>> pq;
  auto push = [&](int l) {
    if (l < 0) return;
    int r = sy[l].next;
    if (r < 0) return;
    auto it = merges_.find(((uint64_t)(uint32_t)sy[l].id << 32) | (uint32_t)sy[r].id);
    if (it != merges_.end()) pq.push({it->second.rank, l, sy[l].id, sy[r].id});
  };
  for (int i = 0; i + 1 < (int)sy.size(); ++i) push(i);
  while (!pq.empty()) {
    Cand c = pq.top();
    pq.pop();
    Sym& L = sy[c.left];
    if (L.id != c.lid || L.next < 0 || sy[L.next].id != c.rid) continue;  // stale
    int r = L.next;
    L.id = (int)merges_.at(((uint64_t)(uint32_t)c.lid << 32) | (uint32_t)c.rid).result;
    L.next = sy[r].next;
    if (L.next >= 0) sy[L.next].prev = c.left;
    sy[r].id = -1;  // dead
    push(L.prev);
    push(c.left);
  }
  for (int i = 0; i >= 0; i = sy[i].next) out.push_back(sy[i].id);
}

std::vector<int> Tokenizer::encode(std::string_view text, bool parse_special) const {
  std::vector<int> out;
  size_t seg = 0, i = 0;
  while (i < text.size()) {
    int hit = -1;
    if (parse_special && text[i] == '<') {
      for (int id : specials_) {
        const std::string& v = vocab_[id];
        if (text.compare(i, v.size(), v) == 0) {
          hit = id;
          break;
        }
      }
    }
    if (hit < 0) {
      ++i;
      continue;
    }
    if (i > seg) bpe(text.substr(seg, i - seg), out);
    out.push_back(hit);
    i += vocab_[hit].size();
    seg = i;
  }
  if (seg < text.size()) bpe(text.substr(seg), out);
  return out;
}

std::string Tokenizer::piece(int id) const {
  if (id < 0 || id >= (int)vocab_.size()) return "";
  if (kind_[id] == 1) return std::string(1, (char)std::stoi(vocab_[id].substr(3, 2), nullptr, 16));
  const std::string& v = vocab_[id];
  if (kind_[id] == 2) return v;
  std::string out;
  for (size_t i = 0; i < v.size();) {
    if (v.compare(i, 3, kSpace) == 0) {
      out += ' ';
      i += 3;
    } else {
      out += v[i++];
    }
  }
  return out;
}

std::string Tokenizer::decode(const std::vector<int>& ids, bool skip_special) const {
  std::string out;
  for (int id : ids) {
    if (skip_special && is_special(id)) continue;
    out += piece(id);
  }
  return out;
}

}  // namespace g4
