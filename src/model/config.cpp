#include "model/config.h"

#include <cmath>

#include "util/common.h"

namespace g4 {

int ModelConfig::n_full_layers() const {
  int n = 0;
  for (int l = 0; l < n_layers; ++l) n += is_full(l);
  return n;
}

static void expect_int(const Json& t, const char* key, int want) {
  const Json* v = t.find(key);
  G4_CHECK(v && v->is_number(), "config: missing %s", key);
  G4_CHECK(v->i64() == want, "config: %s=%lld but this engine is built for %d (Gemma 4 31B dense)", key,
           (long long)v->i64(), want);
}

ModelConfig ModelConfig::from_hf(const Json& cfg) {
  const Json& t = cfg.has("text_config") ? cfg["text_config"] : cfg;
  std::string mt = t.str_or("model_type", "");
  G4_CHECK(mt == "gemma4_text" || mt == "gemma4", "config: model_type '%s' is not gemma4", mt.c_str());

  ModelConfig c;
  expect_int(t, "hidden_size", c.hidden);
  expect_int(t, "intermediate_size", c.ffn);
  expect_int(t, "num_hidden_layers", c.n_layers);
  expect_int(t, "vocab_size", c.vocab);
  expect_int(t, "num_attention_heads", c.n_heads);
  expect_int(t, "head_dim", c.swa_head_dim);
  expect_int(t, "num_key_value_heads", c.swa_kv_heads);
  expect_int(t, "global_head_dim", c.full_head_dim);
  expect_int(t, "num_global_key_value_heads", c.full_kv_heads);
  expect_int(t, "sliding_window", c.swa_window);
  G4_CHECK(t.num_or("hidden_size_per_layer_input", 0) == 0, "config: per-layer inputs not supported");
  G4_CHECK(t.num_or("num_kv_shared_layers", 0) == 0, "config: kv-shared layers not supported");
  const Json* moe = t.find("enable_moe_block");
  G4_CHECK(!moe || (moe->is_bool() && !moe->boolean()), "config: MoE variants not supported");
  const Json* keqv = t.find("attention_k_eq_v");
  G4_CHECK(keqv && keqv->is_bool() && keqv->boolean(), "config: expected attention_k_eq_v=true");
  G4_CHECK(!t.find("attention_bias") || !t["attention_bias"].boolean(), "config: attention bias not supported");
  std::string act = t.str_or("hidden_activation", "gelu_pytorch_tanh");
  G4_CHECK(act == "gelu_pytorch_tanh", "config: activation %s not supported", act.c_str());
  const Json* tie = t.find("tie_word_embeddings");
  if (!tie) tie = cfg.find("tie_word_embeddings");
  G4_CHECK(!tie || tie->boolean(), "config: untied lm_head not supported");

  c.rms_eps = (float)t.num_or("rms_norm_eps", 1e-6);
  const Json* sc = t.find("final_logit_softcapping");
  c.final_logit_softcap = (sc && sc->is_number()) ? (float)sc->num() : 0.0f;

  const Json& lt = t["layer_types"];
  G4_CHECK(lt.size() == (size_t)c.n_layers, "config: layer_types length");
  for (int l = 0; l < c.n_layers; ++l) {
    const std::string& s = lt[l].str();
    if (s == "sliding_attention") c.layer_kind[l] = LayerKind::Sliding;
    else if (s == "full_attention") c.layer_kind[l] = LayerKind::Full;
    else die("config: unknown layer type %s", s.c_str());
  }

  if (const Json* rp = t.find("rope_parameters")) {
    if (const Json* f = rp->find("full_attention")) {
      c.full_rope_theta = (float)f->num_or("rope_theta", c.full_rope_theta);
      c.full_partial_rotary = (float)f->num_or("partial_rotary_factor", c.full_partial_rotary);
      std::string ty = f->str_or("rope_type", "proportional");
      G4_CHECK(ty == "proportional", "config: full-attention rope_type %s unsupported", ty.c_str());
      G4_CHECK(f->num_or("factor", 1.0) == 1.0, "config: rope scaling factor unsupported");
    }
    if (const Json* s = rp->find("sliding_attention")) {
      c.swa_rope_theta = (float)s->num_or("rope_theta", c.swa_rope_theta);
      std::string ty = s->str_or("rope_type", "default");
      G4_CHECK(ty == "default", "config: sliding rope_type %s unsupported", ty.c_str());
    }
  }

  // HF multiplies embeddings by sqrt(hidden) cast to the weight dtype (bf16).
  c.embed_scale = bf16_to_f32(f32_to_bf16(std::sqrt((float)c.hidden)));
  c.bos_id = (int)t.num_or("bos_token_id", 2);
  return c;
}

Json ModelConfig::to_json() const {
  Json j = Json::object();
  j.set("rms_eps", Json::from((double)rms_eps));
  j.set("final_logit_softcap", Json::from((double)final_logit_softcap));
  j.set("embed_scale", Json::from((double)embed_scale));
  j.set("swa_rope_theta", Json::from((double)swa_rope_theta));
  j.set("full_rope_theta", Json::from((double)full_rope_theta));
  j.set("full_partial_rotary", Json::from((double)full_partial_rotary));
  j.set("bos_id", Json::from((int64_t)bos_id));
  Json eos = Json::array();
  for (int e : eos_ids) eos.push(Json::from((int64_t)e));
  j.set("eos_ids", eos);
  std::string kinds;
  for (int l = 0; l < n_layers; ++l) kinds += is_full(l) ? 'F' : 'S';
  j.set("layer_kinds", Json::from(kinds));
  return j;
}

ModelConfig ModelConfig::from_json(const Json& j) {
  ModelConfig c;
  c.rms_eps = (float)j["rms_eps"].num();
  c.final_logit_softcap = (float)j["final_logit_softcap"].num();
  c.embed_scale = (float)j["embed_scale"].num();
  c.swa_rope_theta = (float)j["swa_rope_theta"].num();
  c.full_rope_theta = (float)j["full_rope_theta"].num();
  c.full_partial_rotary = (float)j["full_partial_rotary"].num();
  c.bos_id = (int)j["bos_id"].i64();
  for (size_t i = 0; i < 3 && i < j["eos_ids"].size(); ++i) c.eos_ids[i] = (int)j["eos_ids"][i].i64();
  const std::string& k = j["layer_kinds"].str();
  G4_CHECK((int)k.size() == c.n_layers, "g4m: layer_kinds length");
  for (int l = 0; l < c.n_layers; ++l) c.layer_kind[l] = k[l] == 'F' ? LayerKind::Full : LayerKind::Sliding;
  return c;
}

}  // namespace g4
