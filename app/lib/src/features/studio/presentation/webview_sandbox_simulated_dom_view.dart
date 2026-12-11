import 'package:flutter/material.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../models/webview_observation_event.dart';

/// Simulated DOM view rendered when real iframes are unsupported or disabled.
class WebViewSandboxSimulatedDomView extends StatelessWidget {
  final DomSnapshotObservationEvent snapshot;
  final List<({String href, String label})> links;
  final List<({String id, String placeholder})> inputs;
  final ValueChanged<String> onNavigate;
  final void Function(String selector, String value) onInputChanged;
  final ValueChanged<String> onElementClick;

  const WebViewSandboxSimulatedDomView({
    super.key,
    required this.snapshot,
    required this.links,
    required this.inputs,
    required this.onNavigate,
    required this.onInputChanged,
    required this.onElementClick,
  });

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final seenLinks = <String>{};
    final seenInputs = <String>{};
    final seenButtons = <String>{};

    return SingleChildScrollView(
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          Text(
            snapshot.title,
            style: theme.textTheme.titleMedium?.copyWith(
              fontWeight: FontWeight.bold,
            ),
          ),
          const SizedBox(height: LayoutConstants.spacingSmall),
          Text(
            snapshot.visibleTextSummary,
            style: theme.textTheme.bodyMedium,
          ),
          if (links.isNotEmpty) ...<Widget>[
            const SizedBox(height: LayoutConstants.spacingSmall),
            Wrap(
              spacing: LayoutConstants.spacingSmall,
              runSpacing: LayoutConstants.spacingTiny,
              children: <Widget>[
                for (var i = 0; i < links.length; i++)
                  () {
                    final link = links[i];
                    return KeyedSubtree(
                      key: seenLinks.add(link.href)
                          ? Key('link_${link.href}')
                          : null,
                      child: ActionChip(
                        key: Key('link_${i}_${link.href}'),
                        avatar: const Icon(Icons.link, size: 14.0),
                        label: Text(link.label),
                        onPressed: () => onNavigate(link.href),
                      ),
                    );
                  }(),
              ],
            ),
          ],
          if (inputs.isNotEmpty) ...<Widget>[
            const SizedBox(height: LayoutConstants.spacingSmall),
            for (var i = 0; i < inputs.length; i++)
              () {
                final inp = inputs[i];
                return Padding(
                  key: seenInputs.add(inp.id) ? Key('input_${inp.id}') : null,
                  padding: const EdgeInsets.only(bottom: 8.0),
                  child: TextField(
                    key: Key('input_${i}_${inp.id}'),
                    decoration: InputDecoration(
                      labelText: inp.placeholder,
                      isDense: true,
                    ),
                    onChanged: (v) => onInputChanged('#${inp.id}', v),
                  ),
                );
              }(),
          ],
          const SizedBox(height: LayoutConstants.spacingMedium),
          Wrap(
            spacing: LayoutConstants.spacingSmall,
            runSpacing: LayoutConstants.spacingSmall,
            children: <Widget>[
              for (var i = 0; i < snapshot.interactiveElements.length; i++)
                () {
                  final el = snapshot.interactiveElements[i];
                  final btnIdOrText = el.id ?? el.text;
                  return KeyedSubtree(
                    key: seenButtons.add(btnIdOrText)
                        ? Key('btn_$btnIdOrText')
                        : null,
                    child: ElevatedButton(
                      key: Key('btn_${i}_${el.id ?? el.text}'),
                      onPressed: () => onElementClick(el.selector),
                      child: Text(
                        el.text.isNotEmpty
                            ? el.text
                            : StringConstants.defaultActionLabel,
                      ),
                    ),
                  );
                }(),
            ],
          ),
        ],
      ),
    );
  }
}
