; RUN: circt-translate -import-firrtl %s | FileCheck %s
; RUN: circt-translate -import-firrtl %s | circt-translate -export-firrtl | circt-translate -import-firrtl | FileCheck %s

FIRRTL version 7.0.0
circuit RegistryAnyRef:
  class Item:
    skip

  domain ClockDomain:

  ; CHECK-LABEL: firrtl.module @RegistryAnyRef
  public module RegistryAnyRef:
    input refs: Registry<AnyRef>
    input objects: Registry<Inst<Item>>
    input obj: Inst<Item>
    input clockDomain: Domain of ClockDomain
    input ref: AnyRef

    ; Object and domain values are implicitly cast when inserting into AnyRef registries.
    ; CHECK: [[OBJECT_REF:%.+]] = firrtl.object.anyref_cast %obj : !firrtl.class<@Item()>
    ; CHECK-NEXT: firrtl.registry.insert %refs, [[OBJECT_REF]] : !firrtl.registry<anyref>, !firrtl.anyref
    registry_insert refs, obj
    ; CHECK-NEXT: [[DOMAIN_REF:%.+]] = firrtl.domain.anyref_cast %clockDomain : !firrtl.domain<@ClockDomain()>
    ; CHECK-NEXT: firrtl.registry.insert %refs, [[DOMAIN_REF]] : !firrtl.registry<anyref>, !firrtl.anyref
    registry_insert refs, clockDomain

    ; Values whose types already match do not need a cast.
    ; CHECK-NEXT: firrtl.registry.insert %refs, %ref : !firrtl.registry<anyref>, !firrtl.anyref
    registry_insert refs, ref
    ; CHECK-NEXT: firrtl.registry.insert %objects, %obj : !firrtl.registry<class<@Item()>>, !firrtl.class<@Item()>
    registry_insert objects, obj
