#include "gpux/json.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "gpux/error.hpp"

namespace gpux {

namespace {
const Json kNull;
const Json::Array kEmptyArray;
const Json::Object kEmptyObject;

class Parser {
 public:
  explicit Parser(const std::string& s) : s_(s) {}
  Json parseDocument() {
    Json v = parseValue(0);
    ws();
    if (i_ != s_.size()) fail("trailing characters");
    return v;
  }

 private:
  [[noreturn]] void fail(const char* msg) {
    throw Error(std::string("JSON parse error at offset ") + std::to_string(i_) + ": " + msg);
  }
  void ws() {
    while (i_ < s_.size() && (s_[i_] == ' ' || s_[i_] == '\t' || s_[i_] == '\n' || s_[i_] == '\r')) ++i_;
  }
  bool consume(const char* lit) {
    size_t n = std::strlen(lit);
    if (s_.compare(i_, n, lit) == 0) { i_ += n; return true; }
    return false;
  }
  Json parseValue(int depth) {
    if (depth > 256) fail("nesting too deep");
    ws();
    if (i_ >= s_.size()) fail("unexpected end");
    char c = s_[i_];
    if (c == '{') return parseObject(depth);
    if (c == '[') return parseArray(depth);
    if (c == '"') return Json(parseString());
    if (consume("true")) return Json(true);
    if (consume("false")) return Json(false);
    if (consume("null")) return Json();
    if (c == '-' || (c >= '0' && c <= '9')) return parseNumber();
    fail("unexpected character");
  }
  Json parseObject(int depth) {
    ++i_;
    Json::Object o;
    ws();
    if (i_ < s_.size() && s_[i_] == '}') { ++i_; return Json(std::move(o)); }
    for (;;) {
      ws();
      if (i_ >= s_.size() || s_[i_] != '"') fail("expected key");
      std::string k = parseString();
      ws();
      if (i_ >= s_.size() || s_[i_] != ':') fail("expected ':'");
      ++i_;
      o[k] = parseValue(depth + 1);
      ws();
      if (i_ < s_.size() && s_[i_] == ',') { ++i_; continue; }
      if (i_ < s_.size() && s_[i_] == '}') { ++i_; break; }
      fail("expected ',' or '}'");
    }
    return Json(std::move(o));
  }
  Json parseArray(int depth) {
    ++i_;
    Json::Array a;
    ws();
    if (i_ < s_.size() && s_[i_] == ']') { ++i_; return Json(std::move(a)); }
    for (;;) {
      a.push_back(parseValue(depth + 1));
      ws();
      if (i_ < s_.size() && s_[i_] == ',') { ++i_; continue; }
      if (i_ < s_.size() && s_[i_] == ']') { ++i_; break; }
      fail("expected ',' or ']'");
    }
    return Json(std::move(a));
  }
  static void appendUtf8(std::string& out, unsigned cp) {
    if (cp < 0x80) out += static_cast<char>(cp);
    else if (cp < 0x800) { out += static_cast<char>(0xC0 | (cp >> 6)); out += static_cast<char>(0x80 | (cp & 0x3F)); }
    else if (cp < 0x10000) {
      out += static_cast<char>(0xE0 | (cp >> 12));
      out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
      out += static_cast<char>(0x80 | (cp & 0x3F));
    } else {
      out += static_cast<char>(0xF0 | (cp >> 18));
      out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
      out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
      out += static_cast<char>(0x80 | (cp & 0x3F));
    }
  }
  unsigned hex4() {
    if (i_ + 4 > s_.size()) fail("bad \\u escape");
    unsigned v = 0;
    for (int k = 0; k < 4; ++k) {
      char h = s_[i_++];
      v <<= 4;
      if (h >= '0' && h <= '9') v |= static_cast<unsigned>(h - '0');
      else if (h >= 'a' && h <= 'f') v |= static_cast<unsigned>(h - 'a' + 10);
      else if (h >= 'A' && h <= 'F') v |= static_cast<unsigned>(h - 'A' + 10);
      else fail("bad hex digit");
    }
    return v;
  }
  std::string parseString() {
    ++i_;  // opening quote
    std::string out;
    while (i_ < s_.size()) {
      char c = s_[i_++];
      if (c == '"') return out;
      if (static_cast<unsigned char>(c) < 0x20) fail("control character in string");
      if (c != '\\') { out += c; continue; }
      if (i_ >= s_.size()) fail("bad escape");
      char e = s_[i_++];
      switch (e) {
        case '"': out += '"'; break;
        case '\\': out += '\\'; break;
        case '/': out += '/'; break;
        case 'b': out += '\b'; break;
        case 'f': out += '\f'; break;
        case 'n': out += '\n'; break;
        case 'r': out += '\r'; break;
        case 't': out += '\t'; break;
        case 'u': {
          unsigned cp = hex4();
          if (cp >= 0xD800 && cp <= 0xDBFF && i_ + 6 <= s_.size() && s_[i_] == '\\' && s_[i_ + 1] == 'u') {
            i_ += 2;
            unsigned lo = hex4();
            if (lo >= 0xDC00 && lo <= 0xDFFF) cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
          }
          appendUtf8(out, cp);
          break;
        }
        default: fail("bad escape");
      }
    }
    fail("unterminated string");
  }
  Json parseNumber() {
    const char* begin = s_.c_str() + i_;
    char* end = nullptr;
    double d = std::strtod(begin, &end);
    if (end == begin) fail("bad number");
    i_ += static_cast<size_t>(end - begin);
    return Json(d);
  }
  const std::string& s_;
  size_t i_ = 0;
};
}  // namespace

Json Json::parse(const std::string& text) { return Parser(text).parseDocument(); }

const Json::Array& Json::items() const { return (t_ == Type::Array && a_) ? *a_ : kEmptyArray; }
const Json::Object& Json::members() const { return (t_ == Type::Object && o_) ? *o_ : kEmptyObject; }

Json& Json::operator[](const std::string& key) {
  if (t_ != Type::Object) { t_ = Type::Object; o_ = std::make_shared<Object>(); }
  else if (o_.use_count() > 1) o_ = std::make_shared<Object>(*o_);  // copy-on-write
  return (*o_)[key];
}
const Json& Json::at(const std::string& key) const {
  if (t_ != Type::Object || !o_) return kNull;
  auto it = o_->find(key);
  return it == o_->end() ? kNull : it->second;
}
bool Json::contains(const std::string& key) const { return t_ == Type::Object && o_ && o_->count(key); }
void Json::push(Json v) {
  if (t_ != Type::Array) { t_ = Type::Array; a_ = std::make_shared<Array>(); }
  else if (a_.use_count() > 1) a_ = std::make_shared<Array>(*a_);
  a_->push_back(std::move(v));
}
size_t Json::size() const {
  if (t_ == Type::Array && a_) return a_->size();
  if (t_ == Type::Object && o_) return o_->size();
  return 0;
}

std::string jsonEscape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 2);
  for (char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof buf, "\\u%04x", static_cast<unsigned>(static_cast<unsigned char>(c)));
          out += buf;
        } else {
          out += c;
        }
    }
  }
  return out;
}

void Json::dumpTo(std::string& out, int indent, int level) const {
  auto nl = [&](int lvl) {
    if (indent < 0) return;
    out += '\n';
    out.append(static_cast<size_t>(indent * lvl), ' ');
  };
  switch (t_) {
    case Type::Null: out += "null"; break;
    case Type::Bool: out += b_ ? "true" : "false"; break;
    case Type::Number: {
      if (!std::isfinite(n_)) { out += "null"; break; }
      char buf[32];
      if (n_ == std::floor(n_) && std::fabs(n_) < 9e15) std::snprintf(buf, sizeof buf, "%.0f", n_);
      else std::snprintf(buf, sizeof buf, "%.10g", n_);
      out += buf;
      break;
    }
    case Type::String: out += '"'; out += jsonEscape(s_); out += '"'; break;
    case Type::Array: {
      out += '[';
      const auto& a = items();
      for (size_t k = 0; k < a.size(); ++k) {
        if (k) out += ',';
        nl(level + 1);
        a[k].dumpTo(out, indent, level + 1);
      }
      if (!a.empty()) nl(level);
      out += ']';
      break;
    }
    case Type::Object: {
      out += '{';
      bool first = true;
      for (const auto& kv : members()) {
        if (!first) out += ',';
        first = false;
        nl(level + 1);
        out += '"'; out += jsonEscape(kv.first); out += "\":";
        if (indent >= 0) out += ' ';
        kv.second.dumpTo(out, indent, level + 1);
      }
      if (!members().empty()) nl(level);
      out += '}';
      break;
    }
  }
}

std::string Json::dump(int indent) const {
  std::string out;
  dumpTo(out, indent, 0);
  return out;
}

}  // namespace gpux
