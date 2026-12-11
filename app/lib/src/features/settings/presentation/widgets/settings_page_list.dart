import 'package:flutter/material.dart';

import '../../../../core/constants/layout_constants.dart';

/// Uniform scrolling list used by every Settings category page.
class SettingsPageList extends StatelessWidget {
  const SettingsPageList({super.key, required this.children});

  final List<Widget> children;

  @override
  Widget build(BuildContext context) {
    return SingleChildScrollView(
      key: const Key('settings_page_vertical_scroll_view'),
      padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: <Widget>[
          for (int i = 0; i < children.length; i++) ...<Widget>[
            if (i > 0) const SizedBox(height: LayoutConstants.spacingMedium),
            children[i],
          ],
        ],
      ),
    );
  }
}
