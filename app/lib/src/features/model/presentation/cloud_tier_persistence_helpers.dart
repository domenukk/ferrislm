part of 'cloud_tier_controls.dart';

extension _UnifiedTierCatalogueHydrationAndPersistenceExt
    on UnifiedTierCatalogueNotifier {
  void _ensureGatewaySubscribed(SettingsConfigGateway gateway) {
    if (!mounted) {
      return;
    }
    final bool bridgeReadyNow = frb_gen.isRealRustLibBridgeReady;
    if (_gatewaySubscription != null &&
        _subscribedWithRealRustBridge == bridgeReadyNow) {
      return;
    }
    final StreamSubscription<frb_config.ConfigOverviewDto>? prior =
        _gatewaySubscription;
    _gatewaySubscription = null;
    if (prior != null) {
      unawaited(prior.cancel());
    }
    try {
      bool terminatedSynchronously = false;
      StreamSubscription<frb_config.ConfigOverviewDto>? sub;
      sub = gateway.updates().listen(
        (frb_config.ConfigOverviewDto updatedDto) {
          if (!mounted || !identical(_gatewaySubscription, sub)) return;
          _syncRemoteModelsFromDto(updatedDto);
        },
        onError: (Object err, StackTrace st) {
          debugPrint(
            '[UnifiedTierCatalogueNotifier] gateway updates error: $err\n$st',
          );
          if (sub == null) {
            terminatedSynchronously = true;
          } else {
            if (identical(_gatewaySubscription, sub)) {
              _gatewaySubscription = null;
            }
            unawaited(sub.cancel());
          }
        },
        onDone: () {
          if (sub == null) {
            terminatedSynchronously = true;
          } else if (identical(_gatewaySubscription, sub)) {
            _gatewaySubscription = null;
          }
        },
        cancelOnError: true,
      );
      if (!terminatedSynchronously) {
        _gatewaySubscription = sub;
        _subscribedWithRealRustBridge = bridgeReadyNow;
      } else {
        unawaited(sub.cancel());
      }
    } on Object catch (err, stackTrace) {
      debugPrint(
        '[UnifiedTierCatalogueNotifier] gateway updates subscription deferred: $err\n$stackTrace',
      );
    }
  }

  Future<void> _hydrateRosterFromRustConfigUnlocked() async {
    final SettingsConfigGateway? gateway = _gateway;
    if (gateway == null || !mounted) return;
    try {
      final frb_config.ConfigOverviewDto snapshot = await gateway.snapshot();
      if (!mounted) return;
      _applyHydratedSnapshot(snapshot);
    } on Object catch (err, stackTrace) {
      debugPrint(
        '[UnifiedTierCatalogueNotifier] roster hydration skipped: $err\n$stackTrace',
      );
    } finally {
      _ensureGatewaySubscribed(gateway);
    }
  }

  void _applyHydratedSnapshot(frb_config.ConfigOverviewDto snapshot) {
    final UnifiedTierCatalogueState cur = _currentState;
    final int seq = ++_mutationSeq;
    final Map<String, String> cloudModels =
        Map<String, String>.from(cur.cloudCatalogueModels);
    final Map<String, String> cloudEndpoints =
        Map<String, String>.from(cur.cloudModelEndpoints);
    final Map<String, String> cloudPresets =
        Map<String, String>.from(cur.cloudModelPresets);
    final Map<ModelTierSlotOption, String?> roster =
        Map<ModelTierSlotOption, String?>.from(cur.activeTierRoster);
    final Map<String, ModelTierSlotOption> tags =
        Map<String, ModelTierSlotOption>.from(cur.modelSizeTierTags);
    final Map<String, int> contextLengths =
        Map<String, int>.from(cur.modelContextLengths);

    for (final frb_config.ConfigRemoteModelEntryDto remoteEntry
        in snapshot.remoteModels) {
      final String rawId = remoteEntry.id.trim();
      if (rawId.isEmpty) continue;
      final String uiId = UnifiedTierCatalogueNotifier._toUiCloudId(rawId);
      if (_userRemovedCloudIds.contains(uiId)) {
        continue;
      }
      if (!cloudModels.containsKey(uiId)) {
        cloudModels[uiId] = remoteEntry.displayName.trim().isNotEmpty
            ? remoteEntry.displayName.trim()
            : rawId;
      }
      if (remoteEntry.endpointUrl.trim().isNotEmpty) {
        cloudEndpoints[uiId] = remoteEntry.endpointUrl.trim();
      }
      if (remoteEntry.preset.trim().isNotEmpty) {
        cloudPresets[uiId] = remoteEntry.preset.trim();
      }
      if (remoteEntry.contextWindow != null &&
          remoteEntry.contextWindow! > 0 &&
          !contextLengths.containsKey(uiId)) {
        contextLengths[uiId] = remoteEntry.contextWindow!;
      }
      if (!tags.containsKey(uiId)) {
        for (final String candidateSlug in remoteEntry.candidateTiers) {
          final ModelTierSlotOption? slot = ModelTierSlotOption.values
              .where(
                (ModelTierSlotOption s) => s.isCloud && s.slug == candidateSlug,
              )
              .firstOrNull;
          if (slot != null) {
            tags[uiId] = slot;
            _tagMutationSeq[uiId] = seq;
            break;
          }
        }
      }
    }

    for (final frb_config.ConfigActiveTierEntryDto entry
        in snapshot.activeModelTiers) {
      final ModelTierSlotOption? slot = ModelTierSlotOption.values
          .where((ModelTierSlotOption s) => s.slug == entry.slot)
          .firstOrNull;
      final String? rawId = entry.modelId?.trim();
      if (slot == null || rawId == null || rawId.isEmpty) continue;
      if (_userMutatedTierSlots.contains(slot)) continue;
      final String id = slot.isCloud
          ? UnifiedTierCatalogueNotifier._toUiCloudId(rawId)
          : rawId;
      roster[slot] = id;
      tags[id] = slot;
      _slotMutationSeq[slot] = seq;
      _tagMutationSeq[id] = seq;
    }

    final Map<String, ModelTierSlotOption> subagentMatrix =
        Map<String, ModelTierSlotOption>.from(cur.subagentTierMatrix);
    for (final frb_config.ConfigSubagentRoleTierDto entry
        in snapshot.subagentRoleTiers) {
      final String? canonicalRole = canonicalizeSubagentRole(entry.role);
      final ModelTierSlotOption? slot = ModelTierSlotOption.values
          .where((ModelTierSlotOption s) => s.slug == entry.slot)
          .firstOrNull;
      if (canonicalRole == null || slot == null) continue;
      if (_userMutatedSubagentRoles.contains(canonicalRole)) {
        continue;
      }
      subagentMatrix[canonicalRole] = slot;
    }

    _updateState(
      cur.copyWith(
        cloudCatalogueModels: cloudModels,
        cloudModelEndpoints: cloudEndpoints,
        cloudModelPresets: cloudPresets,
        activeTierRoster: roster,
        modelSizeTierTags: tags,
        modelContextLengths: contextLengths,
        configuredDefaultContextLength: snapshot.maxContextLength,
        subagentTierMatrix: subagentMatrix,
      ),
    );
  }

  void _syncRemoteModelsFromDto(frb_config.ConfigOverviewDto snapshot) {
    final UnifiedTierCatalogueState cur = _currentState;
    final int seq = ++_mutationSeq;
    final Map<String, String> nextCloudModels = <String, String>{};
    final Map<String, String> nextCloudEndpoints = <String, String>{};
    final Map<String, String> nextCloudPresets = <String, String>{};
    final Map<String, int> nextContextLengths = <String, int>{
      for (final MapEntry<String, int> entry in cur.modelContextLengths.entries)
        if (!entry.key.startsWith(UnifiedTierCatalogueNotifier._cloudIdPrefix))
          entry.key: entry.value,
    };
    final Map<String, ModelTierSlotOption> nextTags =
        Map<String, ModelTierSlotOption>.from(cur.modelSizeTierTags);
    final Map<ModelTierSlotOption, String?> nextRoster =
        Map<ModelTierSlotOption, String?>.from(cur.activeTierRoster);

    for (final frb_config.ConfigRemoteModelEntryDto remoteEntry
        in snapshot.remoteModels) {
      final String rawId = remoteEntry.id.trim();
      if (rawId.isEmpty) continue;
      final String uiId = UnifiedTierCatalogueNotifier._toUiCloudId(rawId);
      final String resolvedLabel = remoteEntry.displayName.trim().isNotEmpty
          ? remoteEntry.displayName.trim()
          : rawId;
      nextCloudModels[uiId] = resolvedLabel;
      if (remoteEntry.endpointUrl.trim().isNotEmpty) {
        nextCloudEndpoints[uiId] = remoteEntry.endpointUrl.trim();
      }
      if (remoteEntry.preset.trim().isNotEmpty) {
        nextCloudPresets[uiId] = remoteEntry.preset.trim();
      }
      if (remoteEntry.contextWindow != null && remoteEntry.contextWindow! > 0) {
        nextContextLengths[uiId] = remoteEntry.contextWindow!;
      } else if (cur.modelContextLengths.containsKey(uiId)) {
        nextContextLengths[uiId] = cur.modelContextLengths[uiId]!;
      }
    }
    for (final String key in nextTags.keys.toList(growable: false)) {
      if (key.startsWith(UnifiedTierCatalogueNotifier._cloudIdPrefix) &&
          !nextCloudModels.containsKey(key)) {
        nextTags.remove(key);
        _tagMutationSeq[key] = seq;
      }
    }
    for (final ModelTierSlotOption slot in ModelTierSlotOption.values) {
      final String? assigned = nextRoster[slot];
      if (slot.isCloud &&
          assigned != null &&
          assigned.startsWith(UnifiedTierCatalogueNotifier._cloudIdPrefix) &&
          !nextCloudModels.containsKey(assigned)) {
        nextRoster[slot] = null;
        _slotMutationSeq[slot] = seq;
      }
    }
    if (!mapEquals(cur.cloudCatalogueModels, nextCloudModels) ||
        !mapEquals(cur.cloudModelEndpoints, nextCloudEndpoints) ||
        !mapEquals(cur.cloudModelPresets, nextCloudPresets) ||
        !mapEquals(cur.modelContextLengths, nextContextLengths) ||
        !mapEquals(cur.modelSizeTierTags, nextTags) ||
        !mapEquals(cur.activeTierRoster, nextRoster)) {
      _updateState(
        cur.copyWith(
          cloudCatalogueModels: nextCloudModels,
          cloudModelEndpoints: nextCloudEndpoints,
          cloudModelPresets: nextCloudPresets,
          modelContextLengths: nextContextLengths,
          modelSizeTierTags: nextTags,
          activeTierRoster: nextRoster,
        ),
      );
    }
  }

  void _schedulePersistTierState() {
    if (_gateway == null &&
        !frb_gen.isRealRustLibBridgeReady &&
        _opQueue == null) {
      return;
    }
    unawaited(_enqueue(_persistTierStateToRustConfigUnlocked));
  }

  Future<void> _persistTierStateToRustConfigUnlocked() async {
    if (!mounted) {
      return;
    }
    final UnifiedTierCatalogueState snapshotState = _currentState;
    final SettingsConfigGateway? gateway = _gateway;
    if (gateway != null) {
      for (final MapEntry<ModelTierSlotOption, String?> entry
          in snapshotState.activeTierRoster.entries) {
        final String? val = entry.value;
        final String? cleanId = (val != null && val.trim().isNotEmpty)
            ? UnifiedTierCatalogueNotifier._stripUiCloudPrefix(val)
            : null;
        try {
          await gateway.applyPatch(
            SettingsTierPatch.modelTierSlotActive(entry.key, cleanId),
          );
        } on Object catch (err, st) {
          debugPrint(
            '[UnifiedTierCatalogueNotifier] active tier patch (${entry.key.slug}) skipped: $err\n$st',
          );
        }
      }
      for (final MapEntry<String, ModelTierSlotOption> entry
          in snapshotState.subagentTierMatrix.entries) {
        final String? canonicalRole = canonicalizeSubagentRole(entry.key);
        if (canonicalRole == null) continue;
        try {
          await gateway.applyPatch(
            SettingsTierPatch.subagentRoleTier(canonicalRole, entry.value),
          );
        } on Object catch (err, st) {
          debugPrint(
            '[UnifiedTierCatalogueNotifier] subagent role patch ($canonicalRole) skipped: $err\n$st',
          );
        }
      }
      return;
    }

    if (!frb_gen.isRealRustLibBridgeReady) {
      return;
    }
    for (final MapEntry<ModelTierSlotOption, String?> entry
        in snapshotState.activeTierRoster.entries) {
      final String? val = entry.value;
      final String? cleanId = (val != null && val.trim().isNotEmpty)
          ? UnifiedTierCatalogueNotifier._stripUiCloudPrefix(val)
          : null;
      try {
        final patch = frb_config.patchModelTierSlotActive(
          slot: entry.key.slug,
          modelId: cleanId,
        );
        await frb_config.configApply(patch: patch);
      } on Object catch (err, st) {
        debugPrint(
          '[UnifiedTierCatalogueNotifier] active tier configApply (${entry.key.slug}) skipped: $err\n$st',
        );
      }
    }
    for (final MapEntry<String, ModelTierSlotOption> entry
        in snapshotState.subagentTierMatrix.entries) {
      final String? canonicalRole = canonicalizeSubagentRole(entry.key);
      if (canonicalRole == null) continue;
      try {
        final patch = frb_config.patchSubagentRoleTier(
          role: canonicalRole,
          slot: entry.value.slug,
        );
        await frb_config.configApply(patch: patch);
      } on Object catch (err, st) {
        debugPrint(
          '[UnifiedTierCatalogueNotifier] subagent role configApply ($canonicalRole) skipped: $err\n$st',
        );
      }
    }
  }
}
