#pragma once
// Minimal JSON value with a strict parser and serializer (no external dependency).
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace gpux {

class Json {
 public:
  enum class Type { Null, Bool, Number, String, Array, Object };
  using Array = std::vector<Json>;
  using Object = std::map<std::string, Json>;

  Json() = default;
  Json(std::nullptr_t) {}
  Json(bool b) : t_(Type::Bool), b_(b) {}
  Json(double d) : t_(Type::Number), n_(d) {}
  Json(int v) : t_(Type::Number), n_(v) {}
  Json(long v) : t_(Type::Number), n_(static_cast<double>(v)) {}
  Json(long long v) : t_(Type::Number), n_(static_cast<double>(v)) {}
  Json(unsigned v) : t_(Type::Number), n_(v) {}
  Json(unsigned long v) : t_(Type::Number), n_(static_cast<double>(v)) {}
  Json(unsigned long long v) : t_(Type::Number), n_(static_cast<double>(v)) {}
  Json(const char* s) : t_(Type::String), s_(s) {}
  Json(std::string s) : t_(Type::String), s_(std::move(s)) {}
  Json(Array a) : t_(Type::Array), a_(std::make_shared<Array>(std::move(a))) {}
  Json(Object o) : t_(Type::Object), o_(std::make_shared<Object>(std::move(o))) {}

  static Json array() { return Json(Array{}); }
  static Json object() { return Json(Object{}); }
  static Json parse(const std::string& text);  ///< throws gpux::Error on malformed input

  Type type() const { return t_; }
  bool isNull() const { return t_ == Type::Null; }
  bool isNumber() const { return t_ == Type::Number; }
  bool isString() const { return t_ == Type::String; }
  bool isObject() const { return t_ == Type::Object; }
  bool isArray() const { return t_ == Type::Array; }

  bool asBool(bool def = false) const { return t_ == Type::Bool ? b_ : def; }
  double asNumber(double def = 0.0) const { return t_ == Type::Number ? n_ : def; }
  std::string asString(const std::string& def = "") const { return t_ == Type::String ? s_ : def; }
  const Array& items() const;
  const Object& members() const;

  /// Object access; operator[] on a non-object converts it to an object.
  Json& operator[](const std::string& key);
  const Json& at(const std::string& key) const;  ///< returns null Json if missing
  bool contains(const std::string& key) const;
  void push(Json v);
  size_t size() const;

  std::string dump(int indent = -1) const;

 private:
  void dumpTo(std::string& out, int indent, int level) const;
  Type t_ = Type::Null;
  bool b_ = false;
  double n_ = 0.0;
  std::string s_;
  std::shared_ptr<Array> a_;
  std::shared_ptr<Object> o_;
};

std::string jsonEscape(const std::string& s);

}  // namespace gpux
