import 'package:flutter/foundation.dart' show SynchronousFuture;
import 'package:flutter/widgets.dart';

import '../constants/string_constants.dart';

/// Lightweight internationalization delegate and string provider for Flm.
class AppLocalizations {
  final Locale locale;

  const AppLocalizations(this.locale);

  static const LocalizationsDelegate<AppLocalizations> delegate =
      _AppLocalizationsDelegate();

  static const List<Locale> supportedLocales = <Locale>[Locale('en', '')];

  static AppLocalizations of(BuildContext context) {
    final instance = Localizations.of<AppLocalizations>(
      context,
      AppLocalizations,
    );
    return instance ?? const AppLocalizations(Locale('en', ''));
  }

  // Common UI accessors
  String get appTitle => StringConstants.appTitle;
  String get navChats => StringConstants.navChats;
  String get navSettings => StringConstants.navSettings;
  String get navModels => StringConstants.navModels;
  String get newChat => StringConstants.newChat;
  String get searchHint => StringConstants.searchConversationsHint;
  String get send => StringConstants.send;
  String get stop => StringConstants.stop;
  String get continueGenerating => StringConstants.continueGenerating;
  String get regenerate => StringConstants.regenerate;
  String get copy => StringConstants.copyMessage;
  String get editAndBranch => StringConstants.editAndBranch;
  String get quoteReply => StringConstants.quoteReply;
  String get deleteBranch => StringConstants.deleteBranch;
}

class _AppLocalizationsDelegate
    extends LocalizationsDelegate<AppLocalizations> {
  const _AppLocalizationsDelegate();

  @override
  bool isSupported(Locale locale) => locale.languageCode == 'en';

  @override
  Future<AppLocalizations> load(Locale locale) =>
      SynchronousFuture<AppLocalizations>(AppLocalizations(locale));

  @override
  bool shouldReload(_AppLocalizationsDelegate old) => false;
}
