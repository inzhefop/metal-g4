#include "server/chat_template.h"

#include <stdexcept>

#include "util/json.h"

namespace g4 {

std::string trim(const std::string& s) {
  auto ws = [](unsigned char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v'; };
  size_t a = 0, b = s.size();
  while (a < b && ws(s[a])) ++a;
  while (b > a && ws(s[b - 1])) --b;
  return s.substr(a, b - a);
}

std::string strip_thinking(const std::string& s) {
  static const std::string open = "<|channel>", close = "<channel|>";
  std::string out;
  size_t i = 0;
  while (true) {  // for part in text.split('<channel|>')
    size_t j = s.find(close, i);
    std::string part = s.substr(i, j == std::string::npos ? std::string::npos : j - i);
    size_t o = part.find(open);
    out += o == std::string::npos ? part : part.substr(0, o);
    if (j == std::string::npos) break;
    i = j + close.size();
  }
  return trim(out);
}

std::vector<ChatMessage> chat_messages_from_json(const Json& msgs) {
  if (!msgs.is_array() || msgs.arr().empty()) throw std::runtime_error("'messages' must be a non-empty array");
  std::vector<ChatMessage> out;
  for (auto& m : msgs.arr()) {
    if (!m.is_object()) throw std::runtime_error("each message must be an object");
    ChatMessage x;
    x.role = m.str_or("role", "user");
    if (const Json* c = m.find("content")) {
      if (c->is_string()) {
        x.parts.push_back(ChatPart{c->str()});
      } else if (c->is_array()) {
        x.is_array = true;
        for (auto& p : c->arr()) {
          if (!p.is_object()) continue;
          const std::string type = p.str_or("type", "");
          ChatPart part;
          if (type == "text") {
            part.text = p.str_or("text", "");
          } else if (type == "image_url" || type == "image") {
            part.image = true;
            const Json* u = p.find(type == "image_url" ? "image_url" : "url");
            if (!u && type == "image") u = p.find("image");
            if (u && u->is_object()) u = u->find("url");
            if (!u || !u->is_string() || u->str().empty()) throw std::runtime_error("image part without a url");
            part.url = u->str();
          } else {
            throw std::runtime_error("unsupported content part type '" + type + "' (text and images only)");
          }
          x.parts.push_back(std::move(part));
        }
      }
    }
    x.reasoning = m.str_or("reasoning_content", m.str_or("reasoning", ""));
    out.push_back(std::move(x));
  }
  return out;
}

ChatRender render_gemma4_chat(const std::vector<ChatMessage>& all, bool thinking) {
  std::vector<const ChatMessage*> msgs;
  for (auto& m : all) msgs.push_back(&m);
  ChatRender r;
  std::string& out = r.text;
  auto is_system = [](const ChatMessage* m) { return m->role == "system" || m->role == "developer"; };

  size_t start = 0;
  if (thinking || (!msgs.empty() && is_system(msgs[0]))) {
    out += "<|turn>system\n";
    if (thinking) out += "<|think|>\n";
    if (!msgs.empty() && is_system(msgs[0])) {
      const ChatMessage& m = *msgs[0];
      if (!m.is_array) {
        out += trim(m.parts.empty() ? std::string() : m.parts[0].text);
      } else {
        for (auto& p : m.parts) out += trim(p.text) + " ";  // image parts: no text, just the space
      }
      start = 1;
    }
    out += "<turn|>\n";
  }
  // Non-tool messages after the system prompt.
  std::vector<const ChatMessage*> loop;
  int last_user = -1;
  for (size_t i = start; i < msgs.size(); ++i) {
    if (msgs[i]->role == "tool") continue;
    if (msgs[i]->role == "user") last_user = (int)loop.size();
    loop.push_back(msgs[i]);
  }
  r.prefill = !loop.empty() && loop.back()->role == "assistant";

  std::string prev_role;
  for (size_t i = 0; i < loop.size(); ++i) {
    const ChatMessage& m = *loop[i];
    const std::string role = m.role == "assistant" ? "model" : m.role == "developer" ? "system" : m.role;
    const bool last = i + 1 == loop.size();
    const bool cont = role == "model" && prev_role == "assistant";
    if (!cont) out += "<|turn>" + role + "\n";
    if (!m.reasoning.empty() && (int)i > last_user) {
      out += "<|channel>thought\n" + m.reasoning + "\n<channel|>";
    } else if (last && r.prefill && !cont && !thinking) {
      out += "<|channel>thought\n<channel|>";  // as in the generation prompt
    }
    for (auto& p : m.parts) {
      if (p.image) {
        out += "<|image|>";
        r.images.push_back(p.url);
      } else {
        out += role == "model" ? strip_thinking(p.text) : trim(p.text);
      }
    }
    const bool into_next = role == "model" && !last && loop[i + 1]->role == "assistant";
    if (!into_next && !(last && r.prefill)) out += "<turn|>\n";
    prev_role = m.role;
  }
  if (!r.prefill) {
    out += "<|turn>model\n";
    if (!thinking) out += "<|channel>thought\n<channel|>";
  }
  return r;
}

}  // namespace g4
