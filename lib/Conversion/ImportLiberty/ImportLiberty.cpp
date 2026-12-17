//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements the Liberty file import functionality.
//
//===----------------------------------------------------------------------===//

#include "circt/Conversion/ImportLiberty.h"
#include "circt/Dialect/Comb/CombDialect.h"
#include "circt/Dialect/Comb/CombOps.h"
#include "circt/Dialect/HW/HWOps.h"
#include "circt/Dialect/SV/SVDialect.h"
#include "circt/Dialect/SV/SVTypes.h"
#include "circt/Dialect/Synth/SynthAttributes.h"
#include "circt/Dialect/Synth/SynthDialect.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/FileUtilities.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Tools/mlir-translate/Translation.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/LogicalResult.h"
#include "llvm/Support/SourceMgr.h"

#define DEBUG_TYPE "import-liberty"

using namespace mlir;
using namespace circt;
using namespace circt::hw;
using namespace circt::comb;

static bool startsWithNumber(StringRef str) {
  return (!str.empty() && llvm::isDigit(str.front())) ||
         (str.starts_with(".") && str.size() > 1 && llvm::isDigit(str[1]));
}

namespace {

/// Liberty token types for lexical analysis
enum class LibertyTokenKind {
  // Literals
  Identifier,
  String,
  Number,

  // Punctuation
  LBrace, // {
  RBrace, // }
  LParen, // (
  RParen, // )
  Colon,  // :
  Semi,   // ;
  Comma,  // ,

  // Special
  EndOfFile,
  Error
};

StringRef stringifyTokenKind(LibertyTokenKind kind) {
  switch (kind) {
  case LibertyTokenKind::Identifier:
    return "identifier";
  case LibertyTokenKind::String:
    return "string";
  case LibertyTokenKind::Number:
    return "number";
  case LibertyTokenKind::LBrace:
    return "'{'";
  case LibertyTokenKind::RBrace:
    return "'}'";
  case LibertyTokenKind::LParen:
    return "'('";
  case LibertyTokenKind::RParen:
    return "')'";
  case LibertyTokenKind::Colon:
    return "':'";
  case LibertyTokenKind::Semi:
    return "';'";
  case LibertyTokenKind::Comma:
    return "','";

  case LibertyTokenKind::EndOfFile:
    return "end of file";
  case LibertyTokenKind::Error:
    return "error";
  }
  return "unknown";
}

struct LibertyToken {
  LibertyTokenKind kind;
  StringRef spelling;
  SMLoc location;

  LibertyToken(LibertyTokenKind kind, StringRef spelling, SMLoc location)
      : kind(kind), spelling(spelling), location(location) {}

  bool is(LibertyTokenKind k) const { return kind == k; }
};

class LibertyLexer {
public:
  LibertyLexer(const llvm::SourceMgr &sourceMgr, MLIRContext *context)
      : sourceMgr(sourceMgr), context(context),
        curBuffer(
            sourceMgr.getMemoryBuffer(sourceMgr.getMainFileID())->getBuffer()),
        curPtr(curBuffer.begin()) {}

  LibertyToken nextToken();
  LibertyToken peekToken();

  SMLoc getCurrentLoc() const { return SMLoc::getFromPointer(curPtr); }

  Location translateLocation(llvm::SMLoc loc) const {
    unsigned mainFileID = sourceMgr.getMainFileID();
    auto lineAndColumn = sourceMgr.getLineAndColumn(loc, mainFileID);
    return FileLineColLoc::get(
        StringAttr::get(
            context,
            sourceMgr.getMemoryBuffer(mainFileID)->getBufferIdentifier()),
        lineAndColumn.first, lineAndColumn.second);
  }

  bool isAtEnd() const { return curPtr >= curBuffer.end(); }

private:
  const llvm::SourceMgr &sourceMgr;
  MLIRContext *context;
  StringRef curBuffer;
  const char *curPtr;

  void skipWhitespaceAndComments();
  LibertyToken lexIdentifier();
  LibertyToken lexString();
  LibertyToken lexNumber();
  bool isNumberStart() const;
  LibertyToken makeToken(LibertyTokenKind kind, const char *start);
};

/// Helper class to parse boolean expressions from Liberty function attributes.
///
/// This parser implements a recursive-descent parser for Liberty boolean
/// expressions with the following operator precedence (highest to lowest):
///   1. NOT (!, ')      - Unary negation (prefix or postfix)
///   2. AND (*, &)      - Conjunction
///   3. XOR (^)         - Exclusive OR
///   4. OR  (+, |)      - Disjunction
///
/// Parentheses can be used to override precedence. The grammar is:
///   OrExpr    -> XorExpr { ('+'|'|') XorExpr }
///   XorExpr   -> AndExpr { '^' AndExpr }
///   AndExpr   -> UnaryExpr { ('*'|'&') UnaryExpr }
///   UnaryExpr -> '!' UnaryExpr | '(' OrExpr ')' ['\''] | ID ['\'] | 0 | 1
class ExpressionParser {
public:
  ExpressionParser(LibertyLexer &lexer, OpBuilder &builder, StringRef expr,
                   const llvm::StringMap<Value> &values, SMLoc baseLoc);

  ParseResult parse(Value &result);

private:
  enum class TokenKind {
    ID,
    AND,
    OR,
    XOR,
    PREFIX_NOT,  // !
    POSTFIX_NOT, // '
    LPAREN,
    RPAREN,
    END
  };

  struct Token {
    TokenKind kind;
    StringRef spelling;
    SMLoc loc;
  };

  LibertyLexer &lexer;
  OpBuilder &builder;
  const llvm::StringMap<Value> &values;
  SMLoc baseLoc;
  const char *exprStart;
  SmallVector<Token> tokens;
  size_t pos = 0;
  Value trueVal = nullptr;
  Value falseVal = nullptr;

  SMLoc getLoc(const char *ptr);
  void tokenize(StringRef expr);
  Token peek() const;
  Token consume();
  Value createNot(Value val, SMLoc loc);
  Value createConstant(bool value, SMLoc loc);

  ParseResult parseOrExpr(Value &result);
  ParseResult parseXorExpr(Value &result);
  ParseResult parseAndExpr(Value &result);
  ParseResult parseUnaryExpr(Value &result);

  InFlightDiagnostic emitError(llvm::SMLoc loc, const Twine &message) const;
};

//===----------------------------------------------------------------------===//
// ExpressionParser Implementation
//===----------------------------------------------------------------------===//

ExpressionParser::ExpressionParser(LibertyLexer &lexer, OpBuilder &builder,
                                   StringRef expr,
                                   const llvm::StringMap<Value> &values,
                                   SMLoc baseLoc)
    : lexer(lexer), builder(builder), values(values), baseLoc(baseLoc),
      exprStart(expr.begin()) {
  tokenize(expr);
}

ParseResult ExpressionParser::parse(Value &result) {
  return parseOrExpr(result);
}

SMLoc ExpressionParser::getLoc(const char *ptr) {
  size_t offset = ptr - exprStart;
  return SMLoc::getFromPointer(baseLoc.getPointer() + 1 + offset);
}

void ExpressionParser::tokenize(StringRef expr) {
  const char *ptr = expr.begin();
  const char *end = expr.end();

  while (ptr < end) {
    // Skip whitespace
    if (isspace(*ptr)) {
      ++ptr;
      continue;
    }

    SMLoc loc = getLoc(ptr);

    // Identifier
    if (isalnum(*ptr) || *ptr == '_') {
      const char *start = ptr;
      while (ptr < end && (isalnum(*ptr) || *ptr == '_'))
        ++ptr;
      tokens.push_back({TokenKind::ID, StringRef(start, ptr - start), loc});
      continue;
    }

    // Operators and punctuation
    switch (*ptr) {
    case '*':
    case '&':
      tokens.push_back({TokenKind::AND, StringRef(ptr, 1), loc});
      break;
    case '+':
    case '|':
      tokens.push_back({TokenKind::OR, StringRef(ptr, 1), loc});
      break;
    case '^':
      tokens.push_back({TokenKind::XOR, StringRef(ptr, 1), loc});
      break;
    case '!':
      tokens.push_back({TokenKind::PREFIX_NOT, StringRef(ptr, 1), loc});
      break;
    case '\'':
      tokens.push_back({TokenKind::POSTFIX_NOT, StringRef(ptr, 1), loc});
      break;
    case '(':
      tokens.push_back({TokenKind::LPAREN, StringRef(ptr, 1), loc});
      break;
    case ')':
      tokens.push_back({TokenKind::RPAREN, StringRef(ptr, 1), loc});
      break;
    }
    ++ptr;
  }

  tokens.push_back({TokenKind::END, "", getLoc(ptr)});
}

ExpressionParser::Token ExpressionParser::peek() const { return tokens[pos]; }

ExpressionParser::Token ExpressionParser::consume() { return tokens[pos++]; }

Value ExpressionParser::createNot(Value val, SMLoc loc) {
  return comb::XorOp::create(builder, lexer.translateLocation(loc), val,
                             createConstant(true, loc));
}

/// Parse OR expressions with lowest precedence.
/// OrExpr -> XorExpr { ('+'|'|') XorExpr }
/// This implements left-associative parsing: A + B + C becomes (A + B) + C
ParseResult ExpressionParser::parseOrExpr(Value &result) {
  Value lhs;
  if (parseXorExpr(lhs))
    return failure();
  while (peek().kind == TokenKind::OR) {
    auto loc = consume().loc;
    Value rhs;
    if (parseXorExpr(rhs))
      return failure();
    lhs = comb::OrOp::create(builder, lexer.translateLocation(loc), lhs, rhs);
  }
  result = lhs;
  return success();
}

/// Parse XOR expressions with medium precedence.
/// XorExpr -> AndExpr { '^' AndExpr }
/// This implements left-associative parsing: A ^ B ^ C becomes (A ^ B) ^ C
ParseResult ExpressionParser::parseXorExpr(Value &result) {
  Value lhs;
  if (parseAndExpr(lhs))
    return failure();
  while (peek().kind == TokenKind::XOR) {
    auto loc = consume().loc;
    Value rhs;
    if (parseAndExpr(rhs))
      return failure();
    lhs = comb::XorOp::create(builder, lexer.translateLocation(loc), lhs, rhs);
  }
  result = lhs;
  return success();
}

/// Parse AND expressions with highest precedence.
/// AndExpr -> UnaryExpr { ('*'|'&'|implicit) UnaryExpr }
/// This implements left-associative parsing: A * B * C becomes (A * B) * C
/// Space between expressions is treated as implicit AND.
ParseResult ExpressionParser::parseAndExpr(Value &result) {
  Value lhs;
  if (parseUnaryExpr(lhs))
    return failure();
  while (peek().kind == TokenKind::AND ||
         (peek().kind == TokenKind::ID || peek().kind == TokenKind::LPAREN ||
          peek().kind == TokenKind::PREFIX_NOT)) {
    auto loc = peek().loc;
    if (peek().kind == TokenKind::AND)
      consume();
    Value rhs;
    if (parseUnaryExpr(rhs))
      return failure();
    lhs = comb::AndOp::create(builder, lexer.translateLocation(loc), lhs, rhs);
  }
  result = lhs;
  return success();
}

/// Parse unary expressions and primary expressions.
/// UnaryExpr -> '!' UnaryExpr | '(' OrExpr ')' ['\''] | ID ['\'] | 0 | 1
ParseResult ExpressionParser::parseUnaryExpr(Value &result) {
  // Prefix NOT (!)
  if (peek().kind == TokenKind::PREFIX_NOT) {
    auto loc = consume().loc;
    Value val;
    if (parseUnaryExpr(val))
      return failure();
    result = createNot(val, loc);
    return success();
  }

  // Parenthesized expression
  if (peek().kind == TokenKind::LPAREN) {
    consume();
    Value val;
    if (parseOrExpr(val))
      return failure();
    if (peek().kind != TokenKind::RPAREN)
      return failure();
    consume();
    // Postfix NOT (')
    if (peek().kind == TokenKind::POSTFIX_NOT) {
      auto loc = consume().loc;
      val = createNot(val, loc);
    }
    result = val;
    return success();
  }

  // Identifier
  if (peek().kind == TokenKind::ID) {
    auto tok = consume();
    StringRef name = tok.spelling;
    if (name == "0" || name == "1") {
      Value val = createConstant(name == "1", tok.loc);
      if (peek().kind == TokenKind::POSTFIX_NOT)
        val = createNot(val, consume().loc);
      result = val;
      return success();
    }
    auto it = values.find(name);
    if (it == values.end())
      return emitError(tok.loc, "variable not found");
    Value val = it->second;
    // Postfix NOT (')
    if (peek().kind == TokenKind::POSTFIX_NOT) {
      auto loc = consume().loc;
      val = createNot(val, loc);
    }
    result = val;
    return success();
  }

  return emitError(peek().loc, "expected expression");
}

InFlightDiagnostic ExpressionParser::emitError(llvm::SMLoc loc,
                                               const Twine &message) const {
  return mlir::emitError(lexer.translateLocation(loc), message);
}

// Parsed result of a Liberty group
struct LibertyGroup {
  StringRef name;
  SMLoc loc;
  SmallVector<Attribute> args;
  struct AttrEntry {
    StringRef name;
    Attribute value;
    SMLoc loc;
    AttrEntry(StringRef name, Attribute value, SMLoc loc)
        : name(name), value(value), loc(loc) {}
  };
  SmallVector<AttrEntry> attrs;
  SmallVector<std::unique_ptr<LibertyGroup>> subGroups;

  // Helper to find an attribute by name
  std::pair<Attribute, SMLoc> getAttribute(StringRef name) const {
    for (const auto &attr : attrs)
      if (attr.name == name)
        return {attr.value, attr.loc};
    return {};
  }

  void eraseSubGroup(llvm::function_ref<bool(const LibertyGroup &)> pred) {
    subGroups.erase(
        llvm::remove_if(subGroups,
                        [pred](const auto &group) { return pred(*group); }),
        subGroups.end());
  }

  LogicalResult checkArgs(
      size_t n,
      llvm::function_ref<LogicalResult(size_t idx, Attribute)> pred) const {
    if (args.size() != n)
      return failure();
    for (size_t i = 0; i < n; ++i)
      if (failed(pred(i, args[i])))
        return failure();
    return success();
  }
};

class LibertyParser {
public:
  LibertyParser(const llvm::SourceMgr &sourceMgr, MLIRContext *context,
                ModuleOp module)
      : lexer(sourceMgr, context), module(module),
        builder(module.getBodyRegion()) {}

  ParseResult parse();

private:
  LibertyLexer lexer;
  ModuleOp module;
  OpBuilder builder;

  // Specific group parsers
  ParseResult parseLibrary();
  ParseResult parseGroupBody(LibertyGroup &group);
  ParseResult parseStatement(LibertyGroup &parent);

  // Lowering methods
  ParseResult
  lowerCell(const LibertyGroup &group, StringAttr &cellNameAttr,
            const llvm::StringMap<const LibertyGroup *> &tableTemplates);

  ParseResult
  parseNLDMTable(const LibertyGroup &group,
                 const llvm::StringMap<const LibertyGroup *> &tableTemplates,
                 synth::NLDMTableAttr &table);

  LogicalResult
  buildTimingArcs(const LibertyGroup &pinGroup,
                  const llvm::StringMap<const LibertyGroup *> &tableTemplates,
                  SmallVector<Attribute> &timingArcs);

  LogicalResult
  collectPorts(const LibertyGroup &cellGroup,
               const llvm::StringMap<const LibertyGroup *> &tableTemplates,
               SmallVector<hw::PortInfo> &ports,
               SmallVector<const LibertyGroup *> &pinGroups,
               SmallVector<Attribute> &timingArcs,
               size_t &numOutputPinMissingFunction);

  LogicalResult buildCellLogic(hw::HWModuleOp moduleOp,
                               ArrayRef<hw::PortInfo> ports,
                               ArrayRef<const LibertyGroup *> pinGroups);

  LogicalResult parseLibertyFloatList(StringRef value, SMLoc loc,
                                      SmallVectorImpl<double> &result) const;

  //===--------------------------------------------------------------------===//
  // Parser for Subgroup of "cell" group.
  //===--------------------------------------------------------------------===//

  Attribute convertGroupToAttr(const LibertyGroup &group);

  // Attribute parsing
  ParseResult parseAttribute(Attribute &result);

  // Expression parsing
  ParseResult parseExpression(Value &result, StringRef expr,
                              const llvm::StringMap<Value> &values, SMLoc loc);

  InFlightDiagnostic emitError(llvm::SMLoc loc, const Twine &message) const {
    return mlir::emitError(lexer.translateLocation(loc), message);
  }

  InFlightDiagnostic emitWarning(llvm::SMLoc loc, const Twine &message) const {
    return mlir::emitWarning(lexer.translateLocation(loc), message);
  }

  ParseResult consume(LibertyTokenKind kind, const Twine &msg) {
    if (lexer.nextToken().is(kind))
      return success();
    return emitError(lexer.getCurrentLoc(), msg);
  }

  ParseResult consumeUntil(LibertyTokenKind kind) {
    while (!lexer.peekToken().is(kind) &&
           lexer.peekToken().kind != LibertyTokenKind::EndOfFile)
      lexer.nextToken();
    if (lexer.peekToken().is(kind))
      return success();
    return emitError(lexer.getCurrentLoc(),
                     " expected " + stringifyTokenKind(kind));
  }

  ParseResult consume(LibertyTokenKind kind) {
    if (lexer.nextToken().is(kind))
      return success();
    return emitError(lexer.getCurrentLoc(),
                     " expected " + stringifyTokenKind(kind));
  }

  ParseResult expect(LibertyTokenKind kind) {
    if (!lexer.peekToken().is(kind))
      return emitError(lexer.getCurrentLoc(),
                       " expected " + stringifyTokenKind(kind));

    return success();
  }

  StringRef getTokenSpelling(const LibertyToken &token) {
    StringRef str = token.spelling;
    if (token.kind == LibertyTokenKind::String)
      str = str.drop_front().drop_back();
    return str;
  }
};

//===----------------------------------------------------------------------===//
// LibertyLexer Implementation
//===----------------------------------------------------------------------===//

void LibertyLexer::skipWhitespaceAndComments() {
  while (curPtr < curBuffer.end()) {
    if (isspace(*curPtr)) {
      ++curPtr;
      continue;
    }

    // Comments
    if (*curPtr == '/' && curPtr + 1 < curBuffer.end()) {
      if (*(curPtr + 1) == '*') { // /* ... */
        curPtr += 2;
        while (curPtr + 1 < curBuffer.end() &&
               (*curPtr != '*' || *(curPtr + 1) != '/'))
          ++curPtr;
        if (curPtr + 1 < curBuffer.end())
          curPtr += 2;
        continue;
      }
      if (*(curPtr + 1) == '/') { // // ...
        while (curPtr < curBuffer.end() && *curPtr != '\n')
          ++curPtr;
        continue;
      }
    }

    // Backslash newline continuation
    if (*curPtr == '\\' && curPtr + 1 < curBuffer.end() &&
        *(curPtr + 1) == '\n') {
      curPtr += 2;
      continue;
    }

    break;
  }
}

LibertyToken LibertyLexer::lexIdentifier() {
  const char *start = curPtr;
  while (curPtr < curBuffer.end() &&
         (llvm::isAlnum(*curPtr) || *curPtr == '_' || *curPtr == '.'))
    ++curPtr;
  return makeToken(LibertyTokenKind::Identifier, start);
}

LibertyToken LibertyLexer::lexString() {
  const char *start = curPtr;
  ++curPtr; // skip opening quote
  while (curPtr < curBuffer.end() && *curPtr != '"') {
    if (*curPtr == '\\' && curPtr + 1 < curBuffer.end())
      ++curPtr; // skip escaped char
    ++curPtr;
  }
  if (curPtr < curBuffer.end())
    ++curPtr; // skip closing quote
  return makeToken(LibertyTokenKind::String, start);
}

LibertyToken LibertyLexer::lexNumber() {
  const char *start = curPtr;
  StringRef rest(curPtr, curBuffer.end() - curPtr);

  if (rest.starts_with("+") || rest.starts_with("-"))
    rest = rest.drop_front();
  rest = rest.drop_while(llvm::isDigit);

  if (rest.consume_front(".")) {
    rest = rest.drop_while(llvm::isDigit);
    if (rest.starts_with(".")) {
      mlir::emitError(translateLocation(SMLoc::getFromPointer(rest.data())),
                      "multiple decimal points in number");
      return makeToken(LibertyTokenKind::Error, start);
    }
  }

  // Consume an exponent such as `e-05` in `1.42e-05`.
  if (rest.starts_with("e") || rest.starts_with("E")) {
    const char *exponent = rest.data();
    rest = rest.drop_front();
    if (rest.starts_with("+") || rest.starts_with("-"))
      rest = rest.drop_front();
    StringRef digits = rest.take_while(llvm::isDigit);
    if (digits.empty()) {
      mlir::emitError(translateLocation(SMLoc::getFromPointer(exponent)),
                      "expected digits in number exponent");
      return makeToken(LibertyTokenKind::Error, start);
    }
    rest = rest.drop_front(digits.size());
  }

  curPtr = rest.data();
  return makeToken(LibertyTokenKind::Number, start);
}

LibertyToken LibertyLexer::makeToken(LibertyTokenKind kind, const char *start) {
  return LibertyToken(kind, StringRef(start, curPtr - start),
                      SMLoc::getFromPointer(start));
}

LibertyToken LibertyLexer::nextToken() {
  skipWhitespaceAndComments();

  if (curPtr >= curBuffer.end())
    return makeToken(LibertyTokenKind::EndOfFile, curPtr);

  const char *start = curPtr;
  char c = *curPtr;

  if (llvm::isAlpha(c) || c == '_')
    return lexIdentifier();

  if (isNumberStart())
    return lexNumber();

  if (c == '"')
    return lexString();

  ++curPtr;
  switch (c) {
  case '{':
    return makeToken(LibertyTokenKind::LBrace, start);
  case '}':
    return makeToken(LibertyTokenKind::RBrace, start);
  case '(':
    return makeToken(LibertyTokenKind::LParen, start);
  case ')':
    return makeToken(LibertyTokenKind::RParen, start);
  case ':':
    return makeToken(LibertyTokenKind::Colon, start);
  case ';':
    return makeToken(LibertyTokenKind::Semi, start);
  case ',':
    return makeToken(LibertyTokenKind::Comma, start);

  default:
    return makeToken(LibertyTokenKind::Error, start);
  }
}

LibertyToken LibertyLexer::peekToken() {
  const char *savedPtr = curPtr;
  LibertyToken token = nextToken();
  curPtr = savedPtr;
  return token;
}

//===----------------------------------------------------------------------===//
// LibertyParser Implementation
//===----------------------------------------------------------------------===//

ParseResult LibertyParser::parse() {
  while (lexer.peekToken().kind != LibertyTokenKind::EndOfFile) {
    auto token = lexer.peekToken();
    // Skip any stray tokens that aren't valid group starts
    if (token.kind != LibertyTokenKind::Identifier ||
        token.spelling != "library") {
      return emitError(token.location, "expected `library` keyword");
    }
    lexer.nextToken();
    if (parseLibrary())
      return failure();
  }
  return success();
}

ParseResult LibertyParser::parseLibrary() {
  LibertyGroup libertyLib;
  if (parseGroupBody(libertyLib))
    return failure();

  // First Pass: collect lu_table_template groups by name so they can be
  // referenced during NLDM table parsing in lowerCell. Liberty tables
  // reference templates by name for their index axes e.g.
  // cell_rise(delay_template_7x7) where the template defines index_1/index_2.

  llvm::StringMap<const LibertyGroup *> tableTemplates;
  for (const auto &stmt : libertyLib.subGroups)
    if (stmt->name == "lu_table_template")
      if (!stmt->args.empty())
        if (auto name = dyn_cast<StringAttr>(stmt->args[0]))
          tableTemplates[name.getValue()] = stmt.get();

  // Second Pass: lower cells, passing the template map through for index
  // lookup.
  DenseSet<StringAttr> seenCells;
  for (auto &stmt : libertyLib.subGroups) {
    if (stmt->name != "cell")
      continue;
    StringAttr cellNameAttr;
    if (lowerCell(*stmt, cellNameAttr, tableTemplates))
      return failure();
    if (!seenCells.insert(cellNameAttr).second)
      return emitError(stmt->loc, "redefinition of cell '" +
                                      cellNameAttr.getValue() + "'");
  }

  libertyLib.eraseSubGroup(
      [](const LibertyGroup &group) { return group.name == "cell"; });
  auto attr = convertGroupToAttr(libertyLib);
  module->setAttr("synth.liberty.library", attr);
  return success();
}

// Parse a template like: lu_table_template (delay_template_6x6) { variable_1:
// total_output_net_capacitance; variable_2: input_net_transition; }
Attribute LibertyParser::convertGroupToAttr(const LibertyGroup &group) {
  SmallVector<NamedAttribute> attrs;
  if (!group.args.empty())
    attrs.push_back(
        builder.getNamedAttr("args", builder.getArrayAttr(group.args)));

  for (const auto &attr : group.attrs)
    attrs.push_back(builder.getNamedAttr(attr.name, attr.value));

  llvm::StringMap<SmallVector<Attribute>> subGroups;
  for (const auto &sub : group.subGroups)
    subGroups[sub->name].push_back(convertGroupToAttr(*sub));

  for (auto &it : subGroups)
    attrs.push_back(
        builder.getNamedAttr(it.getKey(), builder.getArrayAttr(it.getValue())));

  return builder.getDictionaryAttr(attrs);
}

LogicalResult
LibertyParser::parseLibertyFloatList(StringRef value, SMLoc loc,
                                     SmallVectorImpl<double> &result) const {
  SmallVector<StringRef> parts;
  value.split(parts, ',');
  for (auto part : parts) {
    part = part.trim();
    if (part.empty())
      continue;
    double val;
    if (part.getAsDouble(val))
      return emitError(loc, "expected floating point value in NLDM table");
    result.push_back(val);
  }
  return success();
}

ParseResult LibertyParser::parseNLDMTable(
    const LibertyGroup &group,
    const llvm::StringMap<const LibertyGroup *> &tableTemplates,
    synth::NLDMTableAttr &table) {
  SmallVector<double> index1, index2, values;

  auto parseList = [&](const LibertyGroup &source, StringRef name,
                       SmallVectorImpl<double> &result) -> ParseResult {
    if (auto [attr, loc] = source.getAttribute(name); attr) {
      auto stringAttr = dyn_cast<StringAttr>(attr);
      if (!stringAttr)
        return emitError(loc, "expected string value for NLDM table entry");
      if (failed(parseLibertyFloatList(stringAttr.getValue(), loc, result)))
        return failure();
      return success();
    }

    for (const auto &subGroup : source.subGroups) {
      if (subGroup->name != name)
        continue;
      if (subGroup->args.empty())
        return emitError(subGroup->loc, "NLDM table entry missing value");
      for (auto arg : subGroup->args) {
        auto stringAttr = dyn_cast<StringAttr>(arg);
        if (!stringAttr)
          return emitError(subGroup->loc,
                           "expected string value for NLDM table entry");
        if (failed(parseLibertyFloatList(stringAttr.getValue(), subGroup->loc,
                                         result)))
          return failure();
      }
      return success();
    }

    return success();
  };

  // Table-local indices override template indices when present.
  if (parseList(group, "index_1", index1) ||
      parseList(group, "index_2", index2) || parseList(group, "values", values))
    return failure();

  if (!group.args.empty()) {
    auto templateName = dyn_cast<StringAttr>(group.args[0]);
    if (!templateName)
      return emitError(group.loc, "NLDM table template name must be a string");

    auto it = tableTemplates.find(templateName.getValue());
    if (it == tableTemplates.end())
      return emitError(group.loc, "unknown NLDM table template '")
             << templateName.getValue() << "'";

    if (index1.empty() && parseList(*it->second, "index_1", index1))
      return failure();
    if (index2.empty() && parseList(*it->second, "index_2", index2))
      return failure();
  }

  if (index1.empty())
    return emitError(group.loc, "NLDM table missing index_1");
  if (index2.empty())
    return emitError(group.loc, "NLDM table missing index_2");
  if (values.empty())
    return emitError(group.loc, "NLDM table missing values");

  if (values.size() != index1.size() * index2.size()) {
    return emitError(group.loc, "NLDM table has ")
           << values.size() << " values, expected "
           << index1.size() * index2.size() << " for " << index1.size() << " x "
           << index2.size() << " indices";
  }

  table = synth::NLDMTableAttr::get(
      builder.getContext(),
      DenseF64ArrayAttr::get(builder.getContext(), index1),
      DenseF64ArrayAttr::get(builder.getContext(), index2),
      DenseF64ArrayAttr::get(builder.getContext(), values));
  return success();
}

static bool isNLDMTableGroup(StringRef name) {
  return name == "cell_rise" || name == "cell_fall" ||
         name == "rise_transition" || name == "fall_transition";
}

LogicalResult LibertyParser::buildTimingArcs(
    const LibertyGroup &pinGroup,
    const llvm::StringMap<const LibertyGroup *> &tableTemplates,
    SmallVector<Attribute> &timingArcs) {
  auto pinName = cast<StringAttr>(pinGroup.args[0]);

  for (const auto &child : pinGroup.subGroups) {
    if (child->name != "timing")
      continue;

    auto relatedPin =
        dyn_cast_or_null<StringAttr>(child->getAttribute("related_pin").first);
    auto timingSense =
        dyn_cast_or_null<StringAttr>(child->getAttribute("timing_sense").first);
    if (!relatedPin || !timingSense)
      return emitError(child->loc,
                       "timing related_pin and timing_sense must be strings");

    synth::NLDMTableAttr cellRise, cellFall, riseTransition, fallTransition;
    for (const auto &table : child->subGroups) {
      if (!isNLDMTableGroup(table->name))
        continue;

      synth::NLDMTableAttr parsedTable;
      if (parseNLDMTable(*table, tableTemplates, parsedTable))
        return failure();

      if (table->name == "cell_rise")
        cellRise = parsedTable;
      else if (table->name == "cell_fall")
        cellFall = parsedTable;
      else if (table->name == "rise_transition")
        riseTransition = parsedTable;
      else if (table->name == "fall_transition")
        fallTransition = parsedTable;
    }

    if (!cellRise || !cellFall || !riseTransition || !fallTransition)
      return emitError(child->loc,
                       "NLDM timing arc requires cell_rise, cell_fall, "
                       "rise_transition, and fall_transition tables");

    timingArcs.push_back(synth::NLDMTimingArcAttr::get(
        builder.getContext(), pinName, relatedPin, timingSense, cellRise,
        cellFall, riseTransition, fallTransition));
  }
  return success();
}

LogicalResult LibertyParser::collectPorts(
    const LibertyGroup &cellGroup,
    const llvm::StringMap<const LibertyGroup *> &tableTemplates,
    SmallVector<hw::PortInfo> &ports,
    SmallVector<const LibertyGroup *> &pinGroups,
    SmallVector<Attribute> &timingArcs, size_t &numOutputPinMissingFunction) {

  llvm::DenseSet<StringAttr> seenPins;

  // Gather ports and count output pins without "function" attribute.
  for (const auto &sub : cellGroup.subGroups) {
    if (sub->name != "pin")
      continue;

    pinGroups.push_back(sub.get());
    if (sub->args.empty())
      return emitError(sub->loc, "pin missing name");

    StringAttr pinName = dyn_cast<StringAttr>(sub->args[0]);
    if (!seenPins.insert(pinName).second)
      return emitError(sub->loc,
                       "redefinition of pin '" + pinName.getValue() + "'");

    std::optional<hw::ModulePort::Direction> dir;
    SmallVector<NamedAttribute> pinAttrs;
    bool functionExist = false;

    // Track if this pin has a "function" attribute (only relevant for outputs).
    bool isInOut = false;
    for (const auto &attr : sub->attrs) {
      if (attr.name == "direction") {
        auto val = dyn_cast<StringAttr>(attr.value);
        if (!val)
          return emitError(sub->loc, "pin direction must be a string");
        if (val.getValue() == "input")
          dir = hw::ModulePort::Direction::Input;
        else if (val.getValue() == "output")
          dir = hw::ModulePort::Direction::Output;
        else if (val.getValue() == "inout") {
          dir = hw::ModulePort::Direction::Input;
          isInOut = true;
        } else
          return emitError(sub->loc,
                           "pin direction must be input, output, or inout");
        continue;
      }
      if (attr.name == "function")
        functionExist = true;
      pinAttrs.push_back(builder.getNamedAttr(attr.name, attr.value));
    }

    if (!dir)
      return emitError(sub->loc, "pin direction must be specified");

    if (dir == hw::ModulePort::Direction::Output && !functionExist)
      ++numOutputPinMissingFunction;

    // Build timing arcs for this pin's timing subgroups.
    if (failed(buildTimingArcs(*sub, tableTemplates, timingArcs)))
      return failure();

    // Collect non-timing subgroups as generic attrs
    llvm::StringMap<SmallVector<Attribute>> subGroupAttrs;
    for (const auto &child : sub->subGroups)
      if (child->name != "timing")
        subGroupAttrs[child->name].push_back(convertGroupToAttr(*child));

    for (auto &it : subGroupAttrs)
      pinAttrs.push_back(builder.getNamedAttr(
          it.getKey(), builder.getArrayAttr(it.getValue())));

    auto libertyAttrs = builder.getDictionaryAttr(pinAttrs);
    auto attrs = builder.getDictionaryAttr(
        builder.getNamedAttr("synth.liberty.pin", libertyAttrs));
    mlir::Type portType = builder.getI1Type();
    if (isInOut)
      portType = sv::NetType::get(portType);

    hw::PortInfo port;
    port.name = pinName;
    port.type = portType;
    port.dir = *dir;
    port.attrs = attrs;
    ports.push_back(port);
  }
  return success();
}

LogicalResult
LibertyParser::buildCellLogic(hw::HWModuleOp moduleOp,
                              ArrayRef<hw::PortInfo> ports,
                              ArrayRef<const LibertyGroup *> pinGroups) {

  // All outputs have "function": emit logic into hw.module body.
  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToStart(moduleOp.getBodyBlock());

  llvm::StringMap<Value> portValues;
  for (const auto &port : ports)
    if (port.dir == hw::ModulePort::Direction::Input)
      portValues[port.name.getValue()] =
          moduleOp.getBodyBlock()->getArgument(port.argNum);

  SmallVector<Value> outputs;
  for (const auto &port : ports) {
    if (port.dir != hw::ModulePort::Direction::Output)
      continue;

    auto *it = llvm::find_if(pinGroups, [&](const LibertyGroup *g) {
      assert(g->name == "pin" && "expected pin group");
      // First arg is the pin name
      return cast<StringAttr>(g->args[0]) == port.name;
    });

    if (!it)
      continue;

    const LibertyGroup *pg = *it;
    auto attrPair = pg->getAttribute("function");
    assert(attrPair.first && "output pin missing function attribute");

    Value val;
    if (parseExpression(val, cast<StringAttr>(attrPair.first).getValue(),
                        portValues, attrPair.second))
      return failure();
    outputs.push_back(val);
  }

  moduleOp.getBodyBlock()->getTerminator()->setOperands(outputs);
  return success();
}

ParseResult LibertyParser::lowerCell(
    const LibertyGroup &group, StringAttr &cellNameAttr,
    const llvm::StringMap<const LibertyGroup *> &tableTemplates) {

  if (group.args.empty())
    return emitError(group.loc, "cell missing name");
  cellNameAttr = dyn_cast<StringAttr>(group.args[0]);
  if (!cellNameAttr)
    return emitError(group.loc, "cell name must be a string");

  SmallVector<hw::PortInfo> ports;
  SmallVector<const LibertyGroup *> pinGroups;
  SmallVector<Attribute> timingArcs;
  size_t numOutputPinMissingFunction = 0;

  if (failed(collectPorts(group, tableTemplates, ports, pinGroups, timingArcs,
                          numOutputPinMissingFunction)))
    return failure();

  // Fix up argNum for inputs
  int inputIdx = 0;
  for (auto &p : ports)
    if (p.dir == hw::ModulePort::Direction::Input)
      p.argNum = inputIdx++;
    else
      p.argNum = 0;

  auto loc = lexer.translateLocation(group.loc);
  auto numOutput = ports.size() - inputIdx;

  // Decide whether to create hw.module (with logic) or hw.module.extern (black
  // box) based on whether output pins have "function" attributes.
  // All outputs must either have "function" or all must lack it.

  // Mixed case: some outputs have "function", others don't - error.
  if (numOutputPinMissingFunction != 0 &&
      numOutputPinMissingFunction != numOutput)
    return emitError(group.loc, "cell '")
           << cellNameAttr.getValue()
           << "' has mixed output pins with and without 'function' attribute";

  // All outputs lack "function": emit as hw.module.extern (black box).
  if (numOutputPinMissingFunction == numOutput) {
    auto externOp =
        hw::HWModuleExternOp::create(builder, loc, cellNameAttr, ports);
    if (!timingArcs.empty())
      externOp->setAttr("synth.timing.nldm", builder.getArrayAttr(timingArcs));
    return success();
  }

  // All outputs have "function": emit as hw.module with logic.
  auto moduleOp = hw::HWModuleOp::create(builder, loc, cellNameAttr, ports);

  if (failed(buildCellLogic(moduleOp, ports, pinGroups)))
    return failure();

  if (!timingArcs.empty())
    moduleOp->setAttr("synth.timing.nldm", builder.getArrayAttr(timingArcs));

  return success();
}

ParseResult LibertyParser::parseGroupBody(LibertyGroup &group) {
  // Parse args: ( arg1, arg2 )
  if (lexer.peekToken().kind == LibertyTokenKind::LParen) {
    lexer.nextToken(); // (
    while (lexer.peekToken().kind != LibertyTokenKind::RParen) {
      Attribute arg;
      if (parseAttribute(arg))
        return failure();
      group.args.push_back(arg);
      if (lexer.peekToken().kind == LibertyTokenKind::Comma)
        lexer.nextToken();
    }
    if (consume(LibertyTokenKind::RParen, "expected ')'"))
      return failure();
  }

  // Parse body: { ... }
  if (lexer.peekToken().kind == LibertyTokenKind::LBrace) {
    lexer.nextToken(); // {
    while (lexer.peekToken().kind != LibertyTokenKind::RBrace &&
           lexer.peekToken().kind != LibertyTokenKind::EndOfFile) {
      if (parseStatement(group))
        return failure();
    }
    if (consume(LibertyTokenKind::RBrace, "expected '}'"))
      return failure();
  } else {
    // Optional semicolon if no body
    if (lexer.peekToken().kind == LibertyTokenKind::Semi)
      lexer.nextToken();
  }
  return success();
}

// Parse group, attribute, or define statements
ParseResult LibertyParser::parseStatement(LibertyGroup &parent) {
  auto nameTok = lexer.nextToken();
  if (nameTok.kind != LibertyTokenKind::Identifier)
    return emitError(nameTok.location, "expected identifier");
  StringRef name = nameTok.spelling;

  // Attribute statement.
  if (lexer.peekToken().kind == LibertyTokenKind::Colon) {
    lexer.nextToken(); // :
    Attribute val;
    auto loc = lexer.peekToken().location;
    if (parseAttribute(val))
      return failure();
    parent.attrs.emplace_back(name, val, loc);
    return consume(LibertyTokenKind::Semi, "expected ';'");
  }

  // Group statement.
  if (lexer.peekToken().kind == LibertyTokenKind::LParen) {
    auto subGroup = std::make_unique<LibertyGroup>();
    subGroup->name = name;
    subGroup->loc = nameTok.location;
    if (parseGroupBody(*subGroup))
      return failure();
    parent.subGroups.push_back(std::move(subGroup));
    return success();
  }

  // TODO: Support define.

  return emitError(nameTok.location, "expected ':' or '('");
}

// Parse an attribute value, which can be:
// - A string: "value"
// - A number: 1.23
// - An identifier: value
ParseResult LibertyParser::parseAttribute(Attribute &result) {
  auto token = lexer.peekToken();
  // Number token
  if (token.is(LibertyTokenKind::Number)) {
    lexer.nextToken();
    StringRef numStr = token.spelling;
    double val;
    if (!numStr.getAsDouble(val)) {
      result = builder.getF64FloatAttr(val);
      return success();
    }
    return emitError(token.location, "expected number value");
  }

  // Identifier token
  if (token.is(LibertyTokenKind::Identifier)) {
    lexer.nextToken();
    result = builder.getStringAttr(token.spelling);
    return success();
  }

  if (token.is(LibertyTokenKind::String)) {
    lexer.nextToken();
    result = builder.getStringAttr(getTokenSpelling(token));
    return success();
  }

  return emitError(token.location, "expected attribute value");
}

// Parse boolean expressions from Liberty function attributes
// Supports: *, +, ^, !, (), and identifiers
ParseResult LibertyParser::parseExpression(Value &result, StringRef expr,
                                           const llvm::StringMap<Value> &values,
                                           SMLoc loc) {
  ExpressionParser parser(lexer, builder, expr, values, loc);
  return parser.parse(result);
}

} // namespace


bool LibertyLexer::isNumberStart() const {
  StringRef rest(curPtr, curBuffer.end() - curPtr);
  if (startsWithNumber(rest))
    return true;
  return (rest.starts_with("+") || rest.starts_with("-")) &&
         startsWithNumber(rest.drop_front());
}

Value ExpressionParser::createConstant(bool value, SMLoc loc) {
  Value &cached = value ? trueVal : falseVal;
  if (!cached)
    cached = hw::ConstantOp::create(builder, lexer.translateLocation(loc),
                                    builder.getI1Type(), value ? 1 : 0);
  return cached;
}

namespace circt::liberty {
void registerImportLibertyTranslation() {
  TranslateToMLIRRegistration reg(
      "import-liberty", "Import Liberty file",
      [](llvm::SourceMgr &sourceMgr, MLIRContext *context) {
        ModuleOp module = ModuleOp::create(UnknownLoc::get(context));
        LibertyParser parser(sourceMgr, context, module);
        // Load required dialects
        context->loadDialect<hw::HWDialect>();
        context->loadDialect<sv::SVDialect>();
        context->loadDialect<comb::CombDialect>();
        context->loadDialect<synth::SynthDialect>();

        if (failed(parser.parse()))
          return OwningOpRef<ModuleOp>();
        return OwningOpRef<ModuleOp>(module);
      },
      [](DialectRegistry &registry) {
        registry.insert<HWDialect>();
        registry.insert<sv::SVDialect>();
        registry.insert<comb::CombDialect>();
        registry.insert<synth::SynthDialect>();
      });
}
} // namespace circt::liberty
