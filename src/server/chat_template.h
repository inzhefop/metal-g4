// Gemma 4 chat formatting, a port of the model's chat_template.jinja (without tool calling).
//
//   [<|turn>system\n[<|think|>\n]<system prompt><turn|>\n]
//   <|turn>user\n<text><turn|>\n
//   <|turn>model\n<answer><turn|>\n            (thinking stripped from earlier answers)
//   ...
//   <|turn>model\n<|channel>thought\n<channel|>  (generation prompt; without the empty thought
//                                                 channel when thinking is enabled)
// Like the template: messages are trimmed, consecutive assistant messages share one model turn, a
// later system message becomes its own system turn. tools/check_chat_template.py compares this
// against the Jinja original.
#pragma once
#include <string>
#include <vector>

namespace g4 {

class Json;

struct ChatPart {
  std::string text;
  bool image = false;  // an image part: rendered as <|image|> (url = its source)
  std::string url;
};

struct ChatMessage {
  std::string role;              // system | developer | user | assistant (tool: dropped)
  std::vector<ChatPart> parts;   // one text part for a plain string
  bool is_array = false;         // content was an array of parts
  std::string reasoning;           // assistant reasoning_content
};

struct ChatRender {
  std::string text;      // without <bos>
  bool prefill = false;  // the last message was the assistant's and the model continues it
  std::vector<std::string> images;  // url of each <|image|> in `text`, in order
};

// When the last message is from the assistant, its turn is left open (continue / prefill: the
// empty thought channel is inserted as in a generation prompt) and no generation prompt is added.
ChatRender render_gemma4_chat(const std::vector<ChatMessage>& msgs, bool enable_thinking);

// OpenAI `messages` array -> ChatMessage list (text and image parts: {"type": "image_url",
// "image_url": {"url": ...}} or "image_url": "...", {"type": "image", "url" | "image": ...};
// audio / video throw std::runtime_error). Like the template, images in an array system prompt
// are dropped (only its text is used).
std::vector<ChatMessage> chat_messages_from_json(const Json& messages);

std::string trim(const std::string& s);            // Jinja |trim
std::string strip_thinking(const std::string& s);  // template macro strip_thinking

}  // namespace g4
