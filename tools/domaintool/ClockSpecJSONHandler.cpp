//===- ClockSpecJSONHandler.cpp - Generate Clock Spec JSON from domains ---===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A handler for generating "Clock Spec JSON" format from domain information
// contained in a final MLIR blob (likely compiled with `firtool`).
//
//===----------------------------------------------------------------------===//

#include "llvm/ADT/EquivalenceClasses.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/Regex.h"
#include "llvm/Support/raw_ostream.h"

#include "Handler.h"

using namespace llvm;

namespace circt {
namespace handlers {

/// The kind of relationship between two clock domains.
enum class RelationshipKind {
  /// A synchronous relationship (integer frequency ratio, same source).
  Synchronous,
  /// A rational relationship (non-integer rational frequency ratio, same
  /// source).
  Rational,
  /// An asynchronous relationship (no deterministic phase relationship).
  Async,
  /// Relationship is not yet determined.
  Inferred
};

struct Relationship {
  StringAttr namePattern;
  RelationshipKind relationship;
};

struct Clock {
  StringAttr namePattern;
  SmallVector<Relationship> relationships;
  SmallVector<std::string> clockGates;
};

struct SynchronousData {
  StringAttr namePattern;
  SmallVector<StringAttr> portPatterns;
  std::optional<StringAttr> comment;
};

namespace {

class CustomFlags {
public:
  bool isStatic = false;
  bool isAsync = false;

  /// Read the optional Clock Spec JSON flags from a domain's custom payload.
  static FailureOr<CustomFlags> get(om::evaluator::ObjectValue *domain);

private:
  static FailureOr<bool> getBool(om::evaluator::ObjectValue *custom,
                                 StringRef fieldName);
};

/// The fields of a ClockDomain object.
class ClockDomain {
public:
  StringAttr name;
  /// The source domain and its name, or null if this domain has no source.
  om::evaluator::ObjectValue *source = nullptr;
  StringAttr sourceName;
  StringAttr relationship;
  CustomFlags extra;

  /// Read `object`.  Fail after emitting errors if it is unknown, does not
  /// match the schema, or has unknown or invalid fields.
  static FailureOr<ClockDomain> get(om::evaluator::ObjectValue *object);

  /// Build a clock from the same object passed to get(), validating its
  /// clock gate paths. Relationships are added later.
  FailureOr<Clock> getClock(om::evaluator::ObjectValue *object) const;

private:
  static LogicalResult verifySchema(om::ClassLike cls);
  /// Requires a known object whose schema has been verified.
  static StringAttr getString(om::evaluator::ObjectValue *object,
                              StringRef fieldName);
};

} // namespace

FailureOr<CustomFlags> CustomFlags::get(om::evaluator::ObjectValue *domain) {
  auto field = domain->getField("extra_out");
  if (mlir::failed(field))
    return failure();

  auto *option = dyn_cast<om::evaluator::OptionValue>(field->get());
  if (!option)
    return emitError(domain->getLoc())
           << "field 'extra_out' is not an option value";
  if (option->isUnknown())
    return emitError(domain->getLoc())
           << "domain of class '" << domain->getClassOp().getSymName()
           << "' has no known option value for field 'extra_out'";
  if (!option->hasValue())
    return CustomFlags{};

  auto *custom = dyn_cast<om::evaluator::ObjectValue>(option->getValue().get());
  if (!custom || custom->isUnknown() ||
      custom->getClassOp().getSymName() != "ClockSpecJSONCustom")
    return emitError(domain->getLoc())
           << "field 'extra_out' must reference a known "
              "'ClockSpecJSONCustom' object";

  auto isStatic = getBool(custom, "isStatic");
  if (mlir::failed(isStatic))
    return failure();
  auto isAsync = getBool(custom, "isAsync");
  if (mlir::failed(isAsync))
    return failure();
  if (*isStatic && *isAsync)
    return emitError(custom->getLoc())
           << "ClockSpecJSONCustom fields 'isStatic' and 'isAsync' "
              "cannot both be true";
  return CustomFlags{*isStatic, *isAsync};
}

/// Read a known i1 value from a ClockSpecJSONCustom object.
FailureOr<bool> CustomFlags::getBool(om::evaluator::ObjectValue *custom,
                                     StringRef fieldName) {
  auto field = custom->getField(fieldName);
  if (mlir::failed(field))
    return failure();

  // An Any field can evaluate to a BoolAttr too; require a declared i1.
  auto fieldType = custom->getClassOp().getFieldType(
      StringAttr::get(custom->getContext(), fieldName));
  if (!fieldType || !fieldType->isSignlessInteger(1))
    return emitError(custom->getLoc()) << "ClockSpecJSONCustom field '"
                                       << fieldName << "' must have type i1";

  BoolAttr attr;
  if (auto *value = dyn_cast<om::evaluator::AttributeValue>(field->get());
      value && !value->isUnknown())
    attr = value->getAs<BoolAttr>();
  if (!attr)
    return emitError(custom->getLoc())
           << "ClockSpecJSONCustom field '" << fieldName
           << "' has no known Boolean value";
  return attr.getValue();
}

FailureOr<ClockDomain> ClockDomain::get(om::evaluator::ObjectValue *object) {
  auto cls = object->getClassOp();
  // An unknown domain, e.g., an anonymous one, has no field values.
  if (object->isUnknown())
    return emitError(object->getLoc())
           << "domain of class '" << cls.getSymName() << "' is unknown";
  if (failed(verifySchema(cls)))
    return failure();

  ClockDomain result;
  result.name = getString(object, "name_out");
  bool failed = !result.name;

  auto *option =
      cast<om::evaluator::OptionValue>(object->getField("source_out")->get());
  if (option->isUnknown()) {
    emitError(object->getLoc())
        << "domain of class '" << cls.getSymName()
        << "' has no known option value for field 'source_out'";
    failed = true;
  } else if (option->hasValue()) {
    // The source has the same class, so its schema is already verified.
    auto *source =
        dyn_cast<om::evaluator::ObjectValue>(option->getValue().get());
    if (!source || source->isUnknown() || source->getClassOp() != cls) {
      emitError(object->getLoc())
          << "field 'source_out' must reference a known '" << cls.getSymName()
          << "' object";
      failed = true;
    } else {
      result.source = source;
      result.sourceName = getString(source, "name_out");
      failed |= !result.sourceName;
    }
  }

  result.relationship = getString(object, "relationship_out");
  failed |= !result.relationship;

  auto customFlags = CustomFlags::get(object);
  if (mlir::failed(customFlags)) {
    failed = true;
  } else {
    result.extra = *customFlags;
  }

  if (failed)
    return failure();
  return result;
}

/// Check that `cls` has the fields read by this handler.  Emit an error for
/// each mismatched field.
LogicalResult ClockDomain::verifySchema(om::ClassLike cls) {
  auto *context = cls.getContext();
  auto stringType = om::StringType::get(context);
  std::pair<StringRef, Type> schema[] = {
      {"name_out", stringType},
      {"source_out", om::OptionType::get(om::AnyType::get(context))},
      {"relationship_out", stringType},
      {"clockGates_out",
       om::RegistryType::get(context, om::FrozenPathType::get(context))},
      {"extra_out", om::OptionType::get(om::AnyType::get(context))}};
  bool failed = false;
  for (auto [fieldName, type] : schema) {
    auto fieldType = cls.getFieldType(StringAttr::get(context, fieldName));
    if (fieldType && *fieldType == type)
      continue;
    failed = true;
    auto diag = emitError(cls.getLoc())
                << "domain class '" << cls.getSymName()
                << "' does not match the schema expected by the Clock Spec "
                   "JSON handler: ";
    if (!fieldType)
      diag << "missing field '" << fieldName << "'";
    else
      diag << "field '" << fieldName << "' has type " << *fieldType
           << ", expected " << type;
  }
  return failure(failed);
}

/// Return the value of string field `fieldName`.  Return null after emitting an
/// error if it is unknown.
StringAttr ClockDomain::getString(om::evaluator::ObjectValue *object,
                                  StringRef fieldName) {
  auto *value =
      cast<om::evaluator::AttributeValue>(object->getField(fieldName)->get());
  if (!value->isUnknown())
    return value->getAs<StringAttr>();
  emitError(object->getLoc())
      << "domain of class '" << object->getClassOp().getSymName()
      << "' has no known string value for field '" << fieldName << "'";
  return {};
}

/// Return the name of the target that an association refers to.
///
/// Emit an error and return null if the association is invalid.
static StringAttr
getAssociationRef(om::evaluator::EvaluatorValue *association) {
  auto *path = dyn_cast<om::evaluator::PathValue>(association);
  if (!path) {
    emitError(association->getLoc())
        << "expected associations to be a path, but got "
        << association->getType();
    return {};
  }
  if (!path->getRef()) {
    emitError(association->getLoc())
        << "association is a path to a deleted or unknown target";
    return {};
  }
  // TODO: Add checks that path is empty.
  return path->getRef();
}

FailureOr<Clock>
ClockDomain::getClock(om::evaluator::ObjectValue *object) const {
  // The evaluator represents a registry as a ListValue.
  auto *list =
      cast<om::evaluator::ListValue>(object->getField("clockGates_out")->get());
  if (list->isUnknown())
    return emitError(object->getLoc())
           << "domain of class '" << object->getClassOp().getSymName()
           << "' has no known registry value for field 'clockGates_out'";

  Clock clock{/*namePattern=*/name, /*relationships=*/{}, /*clockGates=*/{}};
  for (const auto &element : list->getElements()) {
    auto *path = cast<om::evaluator::PathValue>(element.get());
    auto kind = path->getTargetKind();
    if (!kind || path->isUnknown() ||
        (kind.getValue() != om::TargetKind::Instance &&
         kind.getValue() != om::TargetKind::MemberInstance) ||
        path->getPath().getPath().empty())
      return emitError(element->getLoc(),
                       "expected clock gate path to target an instance");

    // Match the instance path as a suffix, without the DUT module name.
    std::string pattern;
    for (auto elem : path->getPath()) {
      pattern += "\\.";
      pattern += llvm::Regex::escape(elem.instance.getValue());
    }
    pattern += '$';
    clock.clockGates.push_back(std::move(pattern));
  }
  return clock;
}

/// A handler that generates Clock Spec JSON output from Clock Domain
/// information.  This is an internal format that is an input to further tooling
/// that generates Synopsys Design Constraint (SDC) files.
///
/// Note: this is intended to be replaced by a handler which directly generates
/// SDC files.
class ClockSpecJSON : public Handler {

public:
  bool shouldHandle(Type type) override {
    auto classType = dyn_cast<om::ClassType>(type);
    return classType && classType.getClassName().getValue() == "ClockDomain";
  }

  LogicalResult handle(const ObjectMap &objectMap) override {
    // Clock Spec JSON identifies domains by name, so each name must belong to
    // one object, including names of sources that are not output domains.
    DenseMap<StringAttr, om::evaluator::ObjectValue *> domainsByName;
    auto recordName = [&](om::evaluator::ObjectValue *object,
                          StringAttr name) -> LogicalResult {
      auto [it, inserted] = domainsByName.try_emplace(name, object);
      if (inserted || it->second == object)
        return success();
      return emitError(object->getLoc())
             << "multiple domains of class '"
             << object->getClassOp().getSymName() << "' are named '"
             << name.getValue()
             << "', but Clock Spec JSON requires unique names";
    };

    // For a variety of reasons, this could fail.  Track failure, reporting all
    // errors before finally exiting.
    bool failed = false;
    for (auto &[objectValue, associations] : objectMap) {
      // Grab the expected fields and exit on schema mismatch.
      auto domain = ClockDomain::get(objectValue);
      if (mlir::failed(domain))
        return failure();
      auto name = domain->name;

      if (mlir::failed(recordName(objectValue, name)) ||
          (domain->source &&
           mlir::failed(recordName(domain->source, domain->sourceName))))
        return failure();

      // Insert this domain into its own equivalence class.  Then, if this
      // domain specifies a "source" relationship (either synchronous or
      // rational), merge it into the same equivalence class as its source.
      syncEquivalenceClasses.insert(name);

      // Track the relationship kind for this domain.
      RelationshipKind kind = RelationshipKind::Inferred;
      if (domain->relationship.getValue() == "synchronous")
        kind = RelationshipKind::Synchronous;
      else if (domain->relationship.getValue() == "rational")
        kind = RelationshipKind::Rational;

      // If this domain specifies a source, merge it into that source's
      // equivalence class and record the relationship.
      if (auto source = domain->sourceName) {
        syncEquivalenceClasses.insert(source);
        syncEquivalenceClasses.unionSets(source, name);
        domainRelationships[name] = {source, kind};
      }

      // Add to async ports when the custom payload marks this domain async.
      if (domain->extra.isAsync) {
        for (auto &association : associations) {
          if (auto ref = getAssociationRef(association.get()))
            asyncPorts.push_back(ref);
          else
            failed = true;
        }
        continue;
      }

      // Add to static ports when the custom payload marks this domain static.
      if (domain->extra.isStatic) {
        for (auto &association : associations) {
          if (auto ref = getAssociationRef(association.get()))
            staticPorts.push_back(ref);
          else
            failed = true;
        }
        continue;
      }

      // Otherwise, this is a normal clock association.  Add the clock and
      // populate the associations.
      auto clock = domain->getClock(objectValue);
      if (mlir::failed(clock))
        return failure();
      clocks.push_back(std::move(*clock));

      for (auto &association : associations) {
        auto ref = getAssociationRef(association.get());
        if (!ref) {
          failed = true;
          continue;
        }
        // By convention, domains are named after their clocks. Skip the
        // same-named association in "synchronous_ports" because the clock
        // is already listed in "clocks".
        if (ref.getValue() == name.getValue())
          continue;
        syncPorts.try_emplace(name, SynchronousData{name, {}, {}})
            .first->second.portPatterns.push_back(ref);
      }
    }

    if (failed)
      return failure();

    // Populate clock relationships based on equivalence class leaders
    populateClockRelationships();

    return success();
  }

  LogicalResult emit(raw_ostream &os) override {
    json::OStream json(os, /*indentSize=*/2);
    json.object([&] {
      json.attributeArray("clocks", [&] {
        for (auto &clock : clocks) {
          json.object([&] {
            auto name = clock.namePattern.getValue();
            json.attribute("name_pattern", name);
            json.attribute("define_period",
                           (Twine(name.upper()) + "_PERIOD").str());
            json.attributeArray("clock_relationships", [&] {
              for (auto &rel : clock.relationships) {
                json.object([&] {
                  json.attribute("name_pattern", rel.namePattern.getValue());
                  // Both synchronous and rational are treated as "sync" in the
                  // output JSON.  They both imply a deterministic, bounded
                  // frequency relationship derived from a common source.
                  json.attribute("relationship", "sync");
                });
              }
            });
          });
        }
      });
      json.attributeArray("clock_gates", [&] {
        for (auto &clock : clocks)
          for (auto &path : clock.clockGates)
            json.object([&] {
              json.attribute("path_pattern", path);
              json.attribute("clock", clock.namePattern.getValue());
              json.attribute("enforce_numbering", false);
            });
      });
      json.attributeArray("static_ports", [&] {
        for (auto port : staticPorts)
          json.value(port.getValue());
      });
      json.attributeArray("asynchronous_ports", [&] {
        for (auto port : asyncPorts)
          json.value(port.getValue());
      });
      json.attributeArray("synchronous_ports", [&] {
        for (auto &[_, syncPort] : syncPorts) {
          auto name = syncPort.namePattern.getValue();
          auto &ports = syncPort.portPatterns;
          auto &comment = syncPort.comment;
          json.object([&] {
            json.attribute("name_pattern", name);
            json.attributeArray("port_patterns", [&] {
              for (auto port : ports)
                json.value(port.getValue());
            });
            json.attribute("comment", comment);
          });
        }
      });
    });

    return success();
  }

  void clear() override {
    clocks.clear();
    asyncPorts.clear();
    staticPorts.clear();
    syncPorts.clear();
    domainRelationships.clear();
    syncEquivalenceClasses = EquivalenceClasses<StringAttr>();
  };

private:
  /// Populate clock relationships based on equivalence class leaders.  If a
  /// domain's leader is not itself, it has a sync (or rational, treated the
  /// same in output) relationship to the leader.
  void populateClockRelationships() {
    for (auto &clock : clocks) {
      auto &name = clock.namePattern;

      // Find the leader of this domain's equivalence class
      auto leaderIter = syncEquivalenceClasses.findLeader(name);
      if (leaderIter == syncEquivalenceClasses.member_end())
        continue;

      StringAttr leader = *leaderIter;

      // If this domain is not the leader, add a relationship to the leader.
      // Look up the recorded relationship kind for this domain and fall back to
      // Synchronous if no explicit entry exists.
      if (name != leader) {
        RelationshipKind kind = RelationshipKind::Synchronous;
        auto it = domainRelationships.find(name);
        if (it != domainRelationships.end())
          kind = it->second.relationship;
        clock.relationships.push_back({leader, kind});
      }
    }
  }

  SmallVector<Clock> clocks;
  SmallVector<StringAttr> asyncPorts;
  SmallVector<StringAttr> staticPorts;
  MapVector<StringAttr, SynchronousData> syncPorts;

  /// Map from a domain name to its recorded source relationship (source name +
  /// kind).  Populated during handle() when a domain declares a source.
  DenseMap<StringAttr, Relationship> domainRelationships;

  // Equivalence classes tracking all domains that are related to each other
  // (synchronous or rational) through the transitive closure of source
  // relationships.  The leader of each equivalence class represents the root
  // domain.
  EquivalenceClasses<StringAttr> syncEquivalenceClasses;
};

static bool registeredClockSpecJSONHandler = [] {
  HandlerRegistry::get().registerHandler(std::make_unique<ClockSpecJSON>());
  return true;
}();

} // namespace handlers
} // namespace circt
