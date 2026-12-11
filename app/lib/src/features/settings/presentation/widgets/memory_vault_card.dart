import 'package:flutter/material.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/tool_action_constants.dart';
import '../../../../rust/api/personal_assistant.dart';
import '../../../model/presentation/widgets/onboarding_svg_icons.dart';
import 'memory_vault_card_constants.dart';
import 'memory_vault_new_topic_form.dart';
import 'memory_vault_persona_section.dart';
import 'memory_vault_topics_section.dart';
import 'settings_card_header.dart';

export 'memory_vault_card_constants.dart';
export 'memory_vault_new_topic_form.dart';
export 'memory_vault_persona_section.dart';
export 'memory_vault_topics_section.dart';

/// Calm, flat-divider card for inspecting and editing `.flm/{SOUL,USER,MEMORY}.md`
/// and the `.flm/memory/*.md` topic vault with hybrid Okapi BM25 + RRF recall (`L138.H.2`).
class MemoryVaultCard extends StatefulWidget {
  const MemoryVaultCard({
    super.key,
    this.initialSlots,
    this.initialTopics,
    this.onSavePersona,
    this.onAddTopic,
    this.onDeleteTopic,
    this.onSearch,
  });

  final List<PersonaMarkdownSlotDto>? initialSlots;
  final List<MemoryVaultTopicDto>? initialTopics;
  final Future<PersonaMarkdownSlotDto> Function(
    PersonaMarkdownFileKind kind,
    String content,
  )? onSavePersona;
  final Future<MemoryVaultTopicDto> Function(
    String key,
    String content,
    String description,
  )? onAddTopic;
  final Future<void> Function(String key)? onDeleteTopic;
  final Future<List<MemorySearchHitDto>> Function(String query)? onSearch;

  static const Key cardKey = Key(ToolActionConstants.memoryVaultCardKey);
  static const Key personaSegmentedButtonKey = Key(
    ToolActionConstants.memoryVaultPersonaSegmentedButtonKey,
  );
  static const Key personaTokenCountKey = Key(
    ToolActionConstants.memoryVaultPersonaTokenCountKey,
  );
  static const Key personaEditorFieldKey = Key(
    ToolActionConstants.memoryVaultPersonaEditorFieldKey,
  );
  static const Key savePersonaButtonKey = Key(
    ToolActionConstants.memoryVaultSavePersonaButtonKey,
  );
  static const Key statusNoteKey = Key(
    ToolActionConstants.memoryVaultStatusNoteKey,
  );
  static const Key searchFieldKey = Key(
    ToolActionConstants.memoryVaultSearchFieldKey,
  );
  static const Key emptySearchBannerKey = Key(
    ToolActionConstants.memoryVaultEmptySearchBannerKey,
  );
  static const Key emptyTopicsBannerKey = Key(
    ToolActionConstants.memoryVaultEmptyTopicsBannerKey,
  );
  static const Key newTopicKeyFieldKey = Key(
    ToolActionConstants.memoryVaultNewTopicKeyFieldKey,
  );
  static const Key newTopicContentFieldKey = Key(
    ToolActionConstants.memoryVaultNewTopicContentFieldKey,
  );
  static const Key addTopicButtonKey = Key(
    ToolActionConstants.memoryVaultAddTopicButtonKey,
  );

  static Key searchHitKey(String key) =>
      Key('${ToolActionConstants.memoryVaultSearchHitPrefix}$key');
  static Key topicTileKey(String key) =>
      Key('${ToolActionConstants.memoryVaultTopicTilePrefix}$key');
  static Key deleteTopicKey(String key) =>
      Key('${ToolActionConstants.memoryVaultDeleteTopicPrefix}$key');

  @override
  State<MemoryVaultCard> createState() => _MemoryVaultCardState();
}

class _MemoryVaultCardState extends State<MemoryVaultCard> {
  PersonaMarkdownFileKind _selectedKind = PersonaMarkdownFileKind.soul;
  final Map<PersonaMarkdownFileKind, PersonaMarkdownSlotDto> _slots =
      <PersonaMarkdownFileKind, PersonaMarkdownSlotDto>{};
  List<MemoryVaultTopicDto> _topics = const <MemoryVaultTopicDto>[];
  List<MemorySearchHitDto> _searchHits = const <MemorySearchHitDto>[];
  String _searchQuery = '';
  String? _statusNote;

  late final TextEditingController _personaEditorController;
  late final TextEditingController _searchController;
  late final TextEditingController _newTopicKeyController;
  late final TextEditingController _newTopicContentController;

  @override
  void initState() {
    super.initState();
    _personaEditorController = TextEditingController();
    _searchController = TextEditingController();
    _newTopicKeyController = TextEditingController();
    _newTopicContentController = TextEditingController();
    _loadInitialState();
  }

  @override
  void dispose() {
    _personaEditorController.dispose();
    _searchController.dispose();
    _newTopicKeyController.dispose();
    _newTopicContentController.dispose();
    super.dispose();
  }

  Future<void> _loadInitialState() async {
    if (widget.initialSlots != null || widget.initialTopics != null) {
      if (!mounted) {
        return;
      }
      setState(() {
        if (widget.initialSlots != null) {
          for (final PersonaMarkdownSlotDto slot in widget.initialSlots!) {
            _slots[slot.kind] = slot;
          }
        }
        if (widget.initialTopics != null) {
          _topics = List<MemoryVaultTopicDto>.from(widget.initialTopics!);
        }
        _personaEditorController.text = _slots[_selectedKind]?.content ?? '';
      });
      return;
    }
    if (!PersonalAssistantFfiBindings.isActiveOrRustInitialized) {
      return;
    }
    try {
      final List<PersonaMarkdownSlotDto> loadedSlots =
          await listPersonaMarkdownSlots();
      final List<MemoryVaultTopicDto> loadedTopics =
          await listMemoryVaultTopics();
      if (!mounted) {
        return;
      }
      setState(() {
        for (final PersonaMarkdownSlotDto slot in loadedSlots) {
          _slots[slot.kind] = slot;
        }
        _topics = loadedTopics;
        _personaEditorController.text = _slots[_selectedKind]?.content ?? '';
      });
    } on Object catch (error, stackTrace) {
      debugPrint(
        '[MemoryVaultCard] _loadInitialState failed: $error\n$stackTrace',
      );
      if (!mounted) {
        return;
      }
      setState(() {
        _statusNote = MemoryVaultCardConstants.operationFailedStatus(error);
      });
    }
  }

  void _onSelectPersonaKind(PersonaMarkdownFileKind kind) {
    setState(() {
      _selectedKind = kind;
      _personaEditorController.text = _slots[kind]?.content ?? '';
      _statusNote = null;
    });
  }

  void _onSelectTopic(String key) {
    MemoryVaultTopicDto? matchedTopic;
    for (final MemoryVaultTopicDto topic in _topics) {
      if (topic.key == key) {
        matchedTopic = topic;
        break;
      }
    }
    String resolvedContent = '';
    if (matchedTopic != null) {
      resolvedContent = matchedTopic.content.isNotEmpty
          ? matchedTopic.content
          : matchedTopic.description;
    } else {
      for (final MemorySearchHitDto hit in _searchHits) {
        if (hit.key == key) {
          resolvedContent =
              hit.snippet.isNotEmpty ? hit.snippet : hit.description;
          break;
        }
      }
    }
    setState(() {
      _newTopicKeyController.text = key;
      _newTopicContentController.text = resolvedContent;
      _statusNote = MemoryVaultCardConstants.loadedTopicStatus(key);
    });
  }

  Future<void> _saveCurrentPersonaSlot() async {
    try {
      final PersonaMarkdownSlotDto saved = widget.onSavePersona != null
          ? await widget.onSavePersona!(
              _selectedKind,
              _personaEditorController.text,
            )
          : await savePersonaMarkdownSlot(
              kind: _selectedKind,
              content: _personaEditorController.text,
            );
      if (!mounted) {
        return;
      }
      setState(() {
        _slots[_selectedKind] = saved;
        _personaEditorController.text = saved.content;
        _statusNote = MemoryVaultCardConstants.savedPersonaSlotStatus(
          MemoryVaultPersonaSection.friendlyTitleFor(_selectedKind),
          saved.tokenEstimate,
        );
      });
    } on Object catch (error, stackTrace) {
      debugPrint(
        '[MemoryVaultCard] _saveCurrentPersonaSlot failed: $error\n$stackTrace',
      );
      if (!mounted) {
        return;
      }
      setState(() {
        _statusNote = MemoryVaultCardConstants.operationFailedStatus(error);
      });
    }
  }

  Future<void> _onSearchChanged(String raw) async {
    final String query = raw.trim();
    if (query.isEmpty) {
      if (!mounted) {
        return;
      }
      setState(() {
        _searchQuery = '';
        _searchHits = const <MemorySearchHitDto>[];
      });
      return;
    }
    try {
      final List<MemorySearchHitDto> hits = widget.onSearch != null
          ? await widget.onSearch!(query)
          : await searchMemoryVaultHybrid(
              query: query,
              limit: 10,
            );
      if (!mounted) {
        return;
      }
      setState(() {
        _searchQuery = query;
        _searchHits = hits;
      });
    } on Object catch (error, stackTrace) {
      debugPrint(
        '[MemoryVaultCard] _onSearchChanged failed: $error\n$stackTrace',
      );
      if (!mounted) {
        return;
      }
      setState(() {
        _statusNote = MemoryVaultCardConstants.operationFailedStatus(error);
      });
    }
  }

  Future<void> _addTopic() async {
    final String rawKey = _newTopicKeyController.text.trim();
    final String rawContent = _newTopicContentController.text.trim();
    if (rawKey.isEmpty || rawContent.isEmpty) {
      setState(() {
        _statusNote = MemoryVaultCardConstants.emptyTopicError;
      });
      return;
    }
    try {
      if (widget.onAddTopic != null) {
        final MemoryVaultTopicDto saved = await widget.onAddTopic!(
          rawKey,
          rawContent,
          rawContent.split('\n').first,
        );
        _newTopicKeyController.clear();
        _newTopicContentController.clear();
        if (!mounted) {
          return;
        }
        setState(() {
          _topics = <MemoryVaultTopicDto>[
            for (final MemoryVaultTopicDto existing in _topics)
              if (existing.key != rawKey) existing,
            saved,
          ];
          _statusNote = MemoryVaultCardConstants.savedTopicStatus(rawKey);
        });
        if (_searchQuery.isNotEmpty) {
          await _onSearchChanged(_searchQuery);
        }
        return;
      }
      await putMemoryVaultTopic(
        key: rawKey,
        content: rawContent,
        description: rawContent.split('\n').first,
      );
      _newTopicKeyController.clear();
      _newTopicContentController.clear();
      final List<MemoryVaultTopicDto> refreshed = await listMemoryVaultTopics();
      if (!mounted) {
        return;
      }
      setState(() {
        _topics = refreshed;
        _statusNote = MemoryVaultCardConstants.savedTopicStatus(rawKey);
      });
      if (_searchQuery.isNotEmpty) {
        await _onSearchChanged(_searchQuery);
      }
    } on Object catch (error, stackTrace) {
      debugPrint('[MemoryVaultCard] _addTopic failed: $error\n$stackTrace');
      if (!mounted) {
        return;
      }
      setState(() {
        _statusNote = MemoryVaultCardConstants.operationFailedStatus(error);
      });
    }
  }

  Future<void> _deleteTopic(String key) async {
    try {
      if (widget.onDeleteTopic != null) {
        await widget.onDeleteTopic!(key);
        if (!mounted) {
          return;
        }
        setState(() {
          _topics = _topics
              .where((MemoryVaultTopicDto t) => t.key != key)
              .toList(growable: false);
          _statusNote = MemoryVaultCardConstants.removedTopicStatus(key);
        });
        if (_searchQuery.isNotEmpty) {
          await _onSearchChanged(_searchQuery);
        }
        return;
      }
      await deleteMemoryVaultTopic(key: key);
      final List<MemoryVaultTopicDto> refreshed = await listMemoryVaultTopics();
      if (!mounted) {
        return;
      }
      setState(() {
        _topics = refreshed;
        _statusNote = MemoryVaultCardConstants.removedTopicStatus(key);
      });
      if (_searchQuery.isNotEmpty) {
        await _onSearchChanged(_searchQuery);
      }
    } on Object catch (error, stackTrace) {
      debugPrint('[MemoryVaultCard] _deleteTopic failed: $error\n$stackTrace');
      if (!mounted) {
        return;
      }
      setState(() {
        _statusNote = MemoryVaultCardConstants.operationFailedStatus(error);
      });
    }
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);

    return Card(
      key: MemoryVaultCard.cardKey,
      child: Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            const SettingsCardHeader(
              icon: Icons.menu_book_outlined,
              svgGlyph: OnboardingSvgGlyph.bookMemory,
              title: MemoryVaultCardConstants.cardTitle,
            ),
            const SizedBox(height: LayoutConstants.spacingTiny),
            Text(
              MemoryVaultCardConstants.cardSubtitle,
              style: theme.textTheme.bodySmall?.copyWith(
                color: theme.colorScheme.onSurfaceVariant,
              ),
            ),
            const SizedBox(height: LayoutConstants.spacingSmall),
            MemoryVaultPersonaSection(
              selectedKind: _selectedKind,
              onSelectPersonaKind: _onSelectPersonaKind,
              slots: _slots,
              personaEditorController: _personaEditorController,
              onSavePersonaSlot: _saveCurrentPersonaSlot,
              statusNote: _statusNote,
            ),
            const Divider(height: LayoutConstants.spacingLarge),
            MemoryVaultTopicsSection(
              searchController: _searchController,
              onSearchChanged: _onSearchChanged,
              searchQuery: _searchQuery,
              searchHits: _searchHits,
              topics: _topics,
              onDeleteTopic: _deleteTopic,
              onSelectTopic: _onSelectTopic,
            ),
            const Divider(height: LayoutConstants.spacingLarge),
            MemoryVaultNewTopicForm(
              newTopicKeyController: _newTopicKeyController,
              newTopicContentController: _newTopicContentController,
              onAddTopic: _addTopic,
            ),
          ],
        ),
      ),
    );
  }
}
