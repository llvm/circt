//===- SVDialect.cpp - Implement the SV dialect ---------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements the SV dialect.
//
//===----------------------------------------------------------------------===//

#include "circt/Dialect/SV/SVDialect.h"
#include "circt/Dialect/Comb/CombDialect.h"
#include "circt/Dialect/HW/HWTypes.h"
#include "circt/Dialect/SV/SVOps.h"
#include "circt/Dialect/SV/SVTypes.h"

#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/ManagedStatic.h"

using namespace circt;
using namespace circt::sv;

//===----------------------------------------------------------------------===//
// Dialect specification.
//===----------------------------------------------------------------------===//

namespace {
/// Reject NetType or VarType on output direction module ports. Handle types
/// are only meaningful as an input direction block argument; a module result
/// is always a pure SSA value.
struct SVHandleModulePortTypeInterface : public hw::HWModulePortTypeInterface {
  using HWModulePortTypeInterface::HWModulePortTypeInterface;

  LogicalResult
  verifyHWModulePortType(function_ref<InFlightDiagnostic()> emitError,
                         hw::ModulePort::Direction direction,
                         Type type) const override {
    if (direction == hw::ModulePort::Output) {
      if (isa<NetType>(type))
        return emitError()
               << "sv.net handles are not supported on output ports";
      if (isa<VarType>(type))
        return emitError()
               << "sv.var handles are not supported on output ports";
    }
    return success();
  }
};
} // namespace

void SVDialect::initialize() {
  // Register types and attributes.
  registerTypes();
  registerAttributes();

  // Register interface implementations.
  addInterfaces<SVHandleModulePortTypeInterface>();
}

#define GET_ATTRDEF_CLASSES
#include "circt/Dialect/SV/SVDialect.cpp.inc"

//===----------------------------------------------------------------------===//
// Name conflict resolution
//===----------------------------------------------------------------------===//

/// Return a StringSet that contains all of the reserved names (e.g. Verilog
/// keywords) that we need to avoid for fear of name conflicts.
struct ReservedWordsCreator {
  static void *call() {
    auto set = std::make_unique<StringSet<>>();
    static const char *const reservedWords[] = {
#include "ReservedWords.def"
    };
    for (auto *word : reservedWords)
      set->insert(word);
    return set.release();
  }
};

/// A StringSet that contains all of the reserved names (e.g., Verilog and VHDL
/// keywords) that we need to avoid to prevent naming conflicts.
static llvm::ManagedStatic<StringSet<>, ReservedWordsCreator> reservedWords;

static bool isReservedWord(StringRef name, bool caseInsensitiveKeywords) {
  return reservedWords->contains(caseInsensitiveKeywords ? name.lower() : name);
}

/// Use escaped spellings as keys so equivalent identifiers share an entry.
static SmallString<64> getCanonicalName(StringRef name) {
  SmallString<64> key("\\");
  key.append(name.starts_with("\\") ? name.drop_front() : name);
  return key;
}

void circt::sv::reserveName(StringRef name,
                            llvm::StringMap<size_t> &nextGeneratedNameIDs,
                            bool caseInsensitiveKeywords) {
  if (isReservedWord(name, caseInsensitiveKeywords))
    nextGeneratedNameIDs.insert({name, 0});
  else
    nextGeneratedNameIDs.insert({getCanonicalName(name), 0});
}

/// Given string \p origName, generate a new name if it conflicts with any
/// keyword or any other name in the set \p recordNames. Use the int \p
/// nextGeneratedNameID as a counter for suffix. Update the \p recordNames with
/// the generated name and return the StringRef.
StringRef
circt::sv::resolveKeywordConflict(StringRef origName,
                                  llvm::StringMap<size_t> &nextGeneratedNameIDs,
                                  bool caseInsensitiveKeywords) {
  // Get the list of reserved words we need to avoid.  We could prepopulate this
  // into the used words cache, but it is large and immutable, so we just query
  // it when needed.

  bool escaped = origName.starts_with("\\");
  bool isReserved = isReservedWord(origName, caseInsensitiveKeywords);
  auto nameBuffer = getCanonicalName(origName);
  // Unescaped keyword entries track suffix counters, not emitted identifiers.
  auto [it, inserted] = nextGeneratedNameIDs.insert(
      {isReserved ? origName : nameBuffer.str(), 0});

  // Fast path: name is valid
  if (inserted && !isReserved)
    return it->getKey().drop_front(escaped ? 0 : 1);

  // We need to mutate the name, get the copy ready.
  nameBuffer.push_back('_');
  auto baseSize = nameBuffer.size();
  auto &nextGeneratedNameID = it->second;

  while (1) {
    // We need to auto-unique it.
    auto suffix = llvm::utostr(nextGeneratedNameID++);
    nameBuffer.append(suffix.begin(), suffix.end());

    // The name may be unique.  No keywords have an underscore followed by a
    // number, so don't check that again.
    auto [it, inserted] = nextGeneratedNameIDs.insert({nameBuffer, 0});
    if (inserted)
      return it->getKey().drop_front(escaped ? 0 : 1);

    // Chop off the suffix and try again until we get a unique name..
    nameBuffer.resize(baseSize);
  }
}

static bool isValidVerilogCharacterFirst(char ch) {
  return llvm::isAlpha(ch) || ch == '_';
}

static bool isValidVerilogCharacter(char ch) {
  return isValidVerilogCharacterFirst(ch) || llvm::isDigit(ch) || ch == '$';
}

static bool isSimpleName(StringRef name) {
  return !name.empty() && isValidVerilogCharacterFirst(name.front()) &&
         llvm::all_of(name, isValidVerilogCharacter);
}

bool circt::sv::isEscapedName(StringRef name) {
  if (name.size() < 2 || name.front() != '\\')
    return false;
  return llvm::all_of(name.drop_front(), [](char ch) {
    return llvm::isPrint(ch) && !llvm::isSpace(ch);
  });
}

/// Legalize the specified name for use in SV output. Auto-uniquifies the name
/// through \c resolveKeywordConflict if required. If the name is empty, a
/// unique temp name is created.
StringRef circt::sv::legalizeName(StringRef name,
                                  llvm::StringMap<size_t> &nextGeneratedNameIDs,
                                  bool caseInsensitiveKeywords) {

  // Fastest path: empty name.
  if (name.empty())
    return resolveKeywordConflict("_GEN", nextGeneratedNameIDs,
                                  caseInsensitiveKeywords);

  // Check that the name is valid as the semi-fast path.
  if (isSimpleName(name) || isEscapedName(name))
    return resolveKeywordConflict(name, nextGeneratedNameIDs,
                                  caseInsensitiveKeywords);

  SmallString<64> escapedName("\\");
  escapedName.append(name);
  if (isEscapedName(escapedName))
    return resolveKeywordConflict(escapedName, nextGeneratedNameIDs,
                                  caseInsensitiveKeywords);

  // The name consists of at least one invalid character.  Escape it.
  SmallString<16> tmpName;
  if (!isValidVerilogCharacterFirst(name.front()) && name.front() != ' ' &&
      name.front() != '.')
    tmpName += '_';
  for (char ch : name) {
    if (isValidVerilogCharacter(ch))
      tmpName += ch;
    else if (ch == ' ' || ch == '.')
      tmpName += '_';
    else {
      tmpName += llvm::utohexstr((unsigned char)ch);
    }
  }

  // Make sure the new valid name does not conflict with any existing names.
  return resolveKeywordConflict(tmpName, nextGeneratedNameIDs,
                                caseInsensitiveKeywords);
}

/// Check if a name is valid for use in SV output by only containing characters
/// allowed in SV identifiers.
///
/// Call \c legalizeName() to obtain a legalized version of the name.
bool circt::sv::isNameValid(StringRef name, bool caseInsensitiveKeywords) {
  return isEscapedName(name) ||
         (isSimpleName(name) && !isReservedWord(name, caseInsensitiveKeywords));
}
