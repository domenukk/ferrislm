import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../constants/layout_constants.dart';
import '../constants/theme_constants.dart';

/// Configures Material 3 themes with dynamic ColorScheme and consistent styling.
abstract final class AppTheme {
  static const String _defaultFontFamily = 'Roboto';

  static final TextTheme _baseLightTextTheme = ThemeData.light().textTheme;
  static final TextTheme _baseDarkTextTheme = ThemeData.dark().textTheme;

  static final ThemeData _defaultLightTheme = _createLightTheme(
    ThemeConstants.primarySeedColor,
  );
  static final ThemeData _defaultDarkTheme = _createDarkTheme(
    ThemeConstants.primarySeedColor,
  );
  static final ThemeData _defaultLightsOutTheme = _createLightsOutTheme(
    ThemeConstants.primarySeedColor,
  );

  /// Builds the light Theme data with crisp, professional slate off-white and rust accents.
  static ThemeData light({Color? dynamicSeed}) {
    if (dynamicSeed == null || dynamicSeed == ThemeConstants.primarySeedColor) {
      return _defaultLightTheme;
    }
    return _createLightTheme(dynamicSeed);
  }

  static ThemeData _createLightTheme(Color seed) {
    final bool isDefaultSeed = seed == ThemeConstants.primarySeedColor;
    final ColorScheme baseScheme = ColorScheme.fromSeed(
      seedColor: seed,
      brightness: Brightness.light,
    );
    final colorScheme = baseScheme.copyWith(
      primary:
          isDefaultSeed ? ThemeConstants.lightPrimaryColor : baseScheme.primary,
      onPrimary: Colors.white,
      primaryContainer: isDefaultSeed
          ? ThemeConstants.lightPrimaryContainer
          : baseScheme.primaryContainer,
      onPrimaryContainer: isDefaultSeed
          ? ThemeConstants.lightOnPrimaryContainer
          : baseScheme.onPrimaryContainer,
      secondary: isDefaultSeed
          ? ThemeConstants.secondarySeedColor
          : baseScheme.secondary,
      onSecondary: Colors.white,
      secondaryContainer: const Color(0xFFEDE3DC),
      onSecondaryContainer: const Color(0xFF2B1912),
      error: isDefaultSeed ? ThemeConstants.lightErrorColor : baseScheme.error,
      onError:
          isDefaultSeed ? ThemeConstants.lightOnErrorColor : baseScheme.onError,
      errorContainer: isDefaultSeed
          ? ThemeConstants.lightErrorContainerColor
          : baseScheme.errorContainer,
      onErrorContainer: isDefaultSeed
          ? ThemeConstants.lightOnErrorContainerColor
          : baseScheme.onErrorContainer,
      surface: ThemeConstants.lightSurfaceColor,
      surfaceDim: const Color(0xFFE5DBD4),
      surfaceBright: Colors.white,
      surfaceContainerLowest: Colors.white,
      surfaceContainerLow: const Color(0xFFF6F1ED),
      surfaceContainer: const Color(0xFFEEE7E2),
      surfaceContainerHigh: const Color(0xFFE5DCD6),
      surfaceContainerHighest: const Color(0xFFD8CEC7),
      onSurface: const Color(0xFF1F1410),
      onSurfaceVariant: const Color(0xFF5C4A43),
      outline: const Color(0xFFB5A59D),
      outlineVariant: const Color(0xFFE9DFD9),
    );
    return _buildTheme(colorScheme, isDark: false);
  }

  /// Builds the dark Theme data with stylish ferrisLM dark reds, oxblood, and rust tones.
  static ThemeData dark({Color? dynamicSeed}) {
    if (dynamicSeed == null || dynamicSeed == ThemeConstants.primarySeedColor) {
      return _defaultDarkTheme;
    }
    return _createDarkTheme(dynamicSeed);
  }

  static ThemeData _createDarkTheme(Color seed) {
    final bool isDefaultSeed = seed == ThemeConstants.primarySeedColor;
    final ColorScheme baseScheme = ColorScheme.fromSeed(
      seedColor: seed,
      brightness: Brightness.dark,
    );
    final colorScheme = baseScheme.copyWith(
      primary:
          isDefaultSeed ? ThemeConstants.primarySeedColor : baseScheme.primary,
      onPrimary: Colors.white,
      primaryContainer: isDefaultSeed
          ? ThemeConstants.secondarySeedColor
          : baseScheme.primaryContainer,
      onPrimaryContainer: const Color(0xFFFFDBCF),
      secondary: isDefaultSeed
          ? ThemeConstants.tertiarySeedColor
          : baseScheme.secondary,
      onSecondary: Colors.white,
      secondaryContainer: ThemeConstants.darkContainerHigh,
      onSecondaryContainer: ThemeConstants.darkOnSurface,
      error: isDefaultSeed ? ThemeConstants.darkErrorColor : baseScheme.error,
      onError:
          isDefaultSeed ? ThemeConstants.darkOnErrorColor : baseScheme.onError,
      errorContainer: isDefaultSeed
          ? ThemeConstants.darkErrorContainerColor
          : baseScheme.errorContainer,
      onErrorContainer: isDefaultSeed
          ? ThemeConstants.darkOnErrorContainerColor
          : baseScheme.onErrorContainer,
      surface: ThemeConstants.darkSurfaceColor,
      surfaceDim: ThemeConstants.darkSurfaceLowest,
      surfaceBright: ThemeConstants.darkContainerHigh,
      surfaceContainerLowest: ThemeConstants.darkSurfaceLowest,
      surfaceContainerLow: ThemeConstants.darkCardColor,
      surfaceContainer: ThemeConstants.darkContainerColor,
      surfaceContainerHigh: ThemeConstants.darkContainerHigh,
      surfaceContainerHighest: ThemeConstants.darkContainerHighest,
      onSurface: ThemeConstants.darkOnSurface,
      onSurfaceVariant: ThemeConstants.darkOnSurfaceVariant,
      outline: const Color(0xFF542819),
      outlineVariant: const Color(0xFF381A10),
    );
    return _buildTheme(colorScheme, isDark: true);
  }

  /// Builds the "Lights Out" theme data with a true pitch-black (#000000) background and deep charcoal-oxblood containers.
  static ThemeData lightsOut({Color? dynamicSeed}) {
    if (dynamicSeed == null || dynamicSeed == ThemeConstants.primarySeedColor) {
      return _defaultLightsOutTheme;
    }
    return _createLightsOutTheme(dynamicSeed);
  }

  static ThemeData _createLightsOutTheme(Color seed) {
    final bool isDefaultSeed = seed == ThemeConstants.primarySeedColor;
    final ColorScheme baseScheme = ColorScheme.fromSeed(
      seedColor: seed,
      brightness: Brightness.dark,
    );
    final colorScheme = baseScheme.copyWith(
      primary:
          isDefaultSeed ? ThemeConstants.primarySeedColor : baseScheme.primary,
      onPrimary: Colors.white,
      primaryContainer: isDefaultSeed
          ? ThemeConstants.secondarySeedColor
          : baseScheme.primaryContainer,
      onPrimaryContainer: const Color(0xFFFFEDE6),
      secondary: isDefaultSeed
          ? ThemeConstants.tertiarySeedColor
          : baseScheme.secondary,
      onSecondary: Colors.white,
      secondaryContainer: ThemeConstants.lightsOutContainerHigh,
      onSecondaryContainer: ThemeConstants.darkOnSurface,
      error: isDefaultSeed ? ThemeConstants.darkErrorColor : baseScheme.error,
      onError:
          isDefaultSeed ? ThemeConstants.darkOnErrorColor : baseScheme.onError,
      errorContainer: isDefaultSeed
          ? ThemeConstants.darkErrorContainerColor
          : baseScheme.errorContainer,
      onErrorContainer: isDefaultSeed
          ? ThemeConstants.darkOnErrorContainerColor
          : baseScheme.onErrorContainer,
      surface: ThemeConstants.lightsOutSurfaceColor,
      surfaceDim: ThemeConstants.lightsOutSurfaceLowest,
      surfaceBright: ThemeConstants.lightsOutContainerHigh,
      surfaceContainerLowest: ThemeConstants.lightsOutSurfaceLowest,
      surfaceContainerLow: ThemeConstants.lightsOutCardColor,
      surfaceContainer: ThemeConstants.lightsOutContainerColor,
      surfaceContainerHigh: ThemeConstants.lightsOutContainerHigh,
      surfaceContainerHighest: ThemeConstants.lightsOutContainerHighest,
      onSurface: ThemeConstants.darkOnSurface,
      onSurfaceVariant: ThemeConstants.darkOnSurfaceVariant,
      outline: const Color(0xFF3A1812),
      outlineVariant: const Color(0xFF240E0A),
    );
    return _buildTheme(colorScheme, isDark: true, isLightsOut: true);
  }

  static ThemeData _buildTheme(
    ColorScheme colorScheme, {
    required bool isDark,
    bool isLightsOut = false,
  }) {
    final cardBg = isLightsOut
        ? ThemeConstants.lightsOutCardColor
        : (isDark
            ? ThemeConstants.darkCardColor
            : ThemeConstants.lightCardColor);
    final dividerColor = isDark
        ? colorScheme.outlineVariant
        : colorScheme.onSurface.withValues(
            alpha: ThemeConstants.dividerOpacity,
          );

    final TextTheme baseTextTheme =
        (isDark ? _baseDarkTextTheme : _baseLightTextTheme).apply(
      fontFamily: _defaultFontFamily,
      bodyColor: colorScheme.onSurface,
      displayColor: colorScheme.onSurface,
    );

    return ThemeData(
      useMaterial3: true,
      fontFamily: 'Roboto',
      textTheme: baseTextTheme,
      colorScheme: colorScheme,
      brightness: colorScheme.brightness,
      scaffoldBackgroundColor: colorScheme.surface,
      snackBarTheme: SnackBarThemeData(
        backgroundColor: isDark
            ? colorScheme.surfaceContainerHigh
            : ThemeConstants.darkContainerHigh,
        contentTextStyle: const TextStyle(
          fontFamily: 'Roboto',
          color: ThemeConstants.darkOnSurface,
          fontSize: 13,
          fontWeight: FontWeight.w500,
        ),
        actionTextColor: ThemeConstants.rustAccentGlow,
        closeIconColor: ThemeConstants.darkOnSurfaceVariant,
        behavior: SnackBarBehavior.floating,
        elevation: 0,
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
        ),
      ),
      cardTheme: CardThemeData(
        color: cardBg,
        elevation: 0,
        surfaceTintColor: Colors.transparent,
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(LayoutConstants.radiusLarge),
        ),
      ),
      dialogTheme: DialogThemeData(
        backgroundColor: cardBg,
        elevation: 0,
        surfaceTintColor: Colors.transparent,
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(LayoutConstants.radiusLarge),
        ),
      ),
      popupMenuTheme: PopupMenuThemeData(
        color: cardBg,
        elevation: 3,
        surfaceTintColor: Colors.transparent,
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
        ),
      ),
      tooltipTheme: TooltipThemeData(
        decoration: BoxDecoration(
          color: isDark
              ? colorScheme.surfaceContainerHighest
              : ThemeConstants.darkContainerHigh,
          borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
        ),
        textStyle: TextStyle(
          fontFamily: _defaultFontFamily,
          color: isDark ? colorScheme.onSurface : ThemeConstants.darkOnSurface,
          fontSize: LayoutConstants.fontSizeBodySmall,
          fontWeight: FontWeight.w500,
        ),
        padding: const EdgeInsets.symmetric(
          horizontal: LayoutConstants.spacingSmall,
          vertical: LayoutConstants.spacingFine,
        ),
      ),
      bottomSheetTheme: BottomSheetThemeData(
        backgroundColor: cardBg,
        modalBackgroundColor: cardBg,
        surfaceTintColor: Colors.transparent,
        elevation: 0,
        shape: const RoundedRectangleBorder(
          borderRadius: BorderRadius.vertical(
            top: Radius.circular(LayoutConstants.radiusLarge),
          ),
        ),
        dragHandleColor: colorScheme.onSurfaceVariant.withValues(
          alpha: ThemeConstants.disabledOpacity,
        ),
      ),
      iconTheme: IconThemeData(
        color: colorScheme.onSurfaceVariant,
        size: LayoutConstants.iconSizeMedium,
      ),
      appBarTheme: AppBarTheme(
        backgroundColor: colorScheme.surface,
        foregroundColor: colorScheme.onSurface,
        surfaceTintColor: Colors.transparent,
        elevation: 0,
        scrolledUnderElevation: 0,
        centerTitle: false,
        systemOverlayStyle: systemOverlayFor(
          colorScheme: colorScheme,
          isDark: isDark,
        ),
        iconTheme: IconThemeData(
          color: colorScheme.onSurfaceVariant,
          size: LayoutConstants.iconSizeMedium,
        ),
        actionsIconTheme: IconThemeData(
          color: colorScheme.onSurfaceVariant,
          size: LayoutConstants.iconSizeMedium,
        ),
        titleTextStyle: TextStyle(
          fontFamily: 'Roboto',
          fontSize: 18.0,
          fontWeight: FontWeight.w600,
          color: colorScheme.onSurface,
        ),
      ),
      iconButtonTheme: IconButtonThemeData(
        style: ButtonStyle(
          foregroundColor: WidgetStateProperty.resolveWith(
            (Set<WidgetState> states) {
              if (states.contains(WidgetState.disabled)) {
                return colorScheme.onSurfaceVariant.withValues(
                  alpha: ThemeConstants.disabledOpacity,
                );
              }
              if (states.contains(WidgetState.selected)) {
                return colorScheme.primary;
              }
              return colorScheme.onSurfaceVariant;
            },
          ),
        ),
      ),
      listTileTheme: ListTileThemeData(
        iconColor: colorScheme.onSurfaceVariant,
        selectedColor: colorScheme.primary,
      ),
      filledButtonTheme: FilledButtonThemeData(
        style: FilledButton.styleFrom(
          elevation: 0,
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
          ),
          padding: const EdgeInsets.symmetric(
            horizontal: LayoutConstants.spacingMedium,
            vertical: LayoutConstants.spacingSmall,
          ),
        ),
      ),
      elevatedButtonTheme: ElevatedButtonThemeData(
        style: ElevatedButton.styleFrom(
          backgroundColor: isDark
              ? colorScheme.surfaceContainerHigh
              : colorScheme.surfaceContainerHigh,
          foregroundColor: colorScheme.onSurface,
          elevation: 0,
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
          ),
        ),
      ),
      outlinedButtonTheme: OutlinedButtonThemeData(
        style: OutlinedButton.styleFrom(
          backgroundColor: colorScheme.surfaceContainerHigh.withValues(
            alpha: 0.72,
          ),
          foregroundColor: colorScheme.onSurface,
          side: BorderSide.none,
          elevation: 0,
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
          ),
        ),
      ),
      textButtonTheme: TextButtonThemeData(
        style: ButtonStyle(
          foregroundColor: WidgetStateProperty.resolveWith<Color>(
            (Set<WidgetState> states) {
              if (states.contains(WidgetState.disabled)) {
                return colorScheme.onSurfaceVariant.withValues(
                  alpha: ThemeConstants.disabledOpacity,
                );
              }
              if (states.contains(WidgetState.hovered) ||
                  states.contains(WidgetState.focused) ||
                  states.contains(WidgetState.pressed)) {
                return colorScheme.onSurface;
              }
              return colorScheme.onSurfaceVariant;
            },
          ),
          shape: WidgetStateProperty.all<OutlinedBorder>(
            RoundedRectangleBorder(
              borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
            ),
          ),
        ),
      ),
      chipTheme: ChipThemeData(
        backgroundColor: Colors.transparent,
        selectedColor: colorScheme.primary.withValues(
          alpha: ThemeConstants.tintOpacitySubtle,
        ),
        color: WidgetStateProperty.resolveWith<Color?>(
          (Set<WidgetState> states) {
            if (states.contains(WidgetState.disabled)) {
              return Colors.transparent;
            }
            if (states.contains(WidgetState.selected)) {
              return colorScheme.primary.withValues(
                alpha: ThemeConstants.tintOpacitySubtle,
              );
            }
            return Colors.transparent;
          },
        ),
        side: BorderSide.none,
        showCheckmark: false,
        checkmarkColor: colorScheme.primary,
        labelStyle: TextStyle(
          fontFamily: 'Roboto',
          color: colorScheme.onSurfaceVariant,
          fontWeight: FontWeight.w500,
        ),
        secondaryLabelStyle: TextStyle(
          fontFamily: 'Roboto',
          color: colorScheme.primary,
          fontWeight: FontWeight.w700,
        ),
        iconTheme: IconThemeData(
          color: colorScheme.onSurfaceVariant,
          size: LayoutConstants.iconSizeSmall,
        ),
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
        ),
        padding: const EdgeInsets.symmetric(
          horizontal: LayoutConstants.spacingSmall,
          vertical: LayoutConstants.spacingTiny,
        ),
      ),
      inputDecorationTheme: InputDecorationTheme(
        filled: true,
        fillColor: colorScheme.surfaceContainer,
        border: OutlineInputBorder(
          borderRadius: BorderRadius.circular(LayoutConstants.radiusLarge),
          borderSide: BorderSide.none,
        ),
        enabledBorder: OutlineInputBorder(
          borderRadius: BorderRadius.circular(LayoutConstants.radiusLarge),
          borderSide: BorderSide.none,
        ),
        focusedBorder: OutlineInputBorder(
          borderRadius: BorderRadius.circular(LayoutConstants.radiusLarge),
          borderSide: BorderSide.none,
        ),
        contentPadding: const EdgeInsets.symmetric(
          horizontal: LayoutConstants.spacingLarge,
          vertical: LayoutConstants.spacingMedium,
        ),
      ),
      navigationRailTheme: NavigationRailThemeData(
        backgroundColor: colorScheme.surface,
        selectedIconTheme: IconThemeData(color: colorScheme.primary),
        unselectedIconTheme: IconThemeData(color: colorScheme.onSurfaceVariant),
        minWidth: LayoutConstants.railCollapsedWidth,
      ),
      sliderTheme: SliderThemeData(
        trackHeight: 4.0,
        activeTrackColor: colorScheme.primary,
        inactiveTrackColor: colorScheme.surfaceContainerHighest,
        thumbColor: colorScheme.primary,
        overlayColor: colorScheme.primary.withValues(alpha: 0.14),
        thumbShape: const RoundSliderThumbShape(enabledThumbRadius: 7.5),
        overlayShape: const RoundSliderOverlayShape(overlayRadius: 15.0),
        tickMarkShape: SliderTickMarkShape.noTickMark,
        activeTickMarkColor: Colors.transparent,
        inactiveTickMarkColor: Colors.transparent,
        valueIndicatorColor: colorScheme.primary,
        valueIndicatorTextStyle: TextStyle(
          fontFamily: 'Roboto',
          color: colorScheme.onPrimary,
          fontWeight: FontWeight.w600,
          fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
        ),
      ),
      segmentedButtonTheme: SegmentedButtonThemeData(
        style: ButtonStyle(
          side: WidgetStateProperty.all(BorderSide.none),
          backgroundColor: WidgetStateProperty.resolveWith(
            (Set<WidgetState> states) {
              if (states.contains(WidgetState.selected)) {
                return colorScheme.primary.withValues(
                  alpha: ThemeConstants.tintOpacitySubtle,
                );
              }
              return colorScheme.surfaceContainer;
            },
          ),
          foregroundColor: WidgetStateProperty.resolveWith(
            (Set<WidgetState> states) {
              if (states.contains(WidgetState.selected)) {
                return colorScheme.primary;
              }
              return colorScheme.onSurfaceVariant;
            },
          ),
        ),
      ),
      switchTheme: SwitchThemeData(
        trackOutlineColor: WidgetStateProperty.all(Colors.transparent),
        trackOutlineWidth: WidgetStateProperty.all(0.0),
        trackColor: WidgetStateProperty.resolveWith(
          (Set<WidgetState> states) {
            if (states.contains(WidgetState.disabled)) {
              return colorScheme.surfaceContainerHighest.withValues(
                alpha: ThemeConstants.disabledOpacity,
              );
            }
            if (states.contains(WidgetState.selected)) {
              return colorScheme.primary;
            }
            return colorScheme.surfaceContainerHighest;
          },
        ),
        thumbColor: WidgetStateProperty.resolveWith(
          (Set<WidgetState> states) {
            if (states.contains(WidgetState.selected)) {
              return colorScheme.onPrimary;
            }
            return colorScheme.onSurfaceVariant;
          },
        ),
      ),
      dividerTheme: DividerThemeData(
        color: dividerColor,
        thickness: 1.0,
        space: 1.0,
      ),
    );
  }

  /// System status & gesture-bar overlay matching the active theme surface.
  static SystemUiOverlayStyle systemOverlayFor({
    required ColorScheme colorScheme,
    required bool isDark,
  }) {
    final Brightness iconBrightness =
        isDark ? Brightness.light : Brightness.dark;
    return SystemUiOverlayStyle(
      statusBarColor: Colors.transparent,
      statusBarIconBrightness: iconBrightness,
      statusBarBrightness: isDark ? Brightness.dark : Brightness.light,
      systemNavigationBarColor: colorScheme.surfaceContainerLowest,
      systemNavigationBarDividerColor: Colors.transparent,
      systemNavigationBarIconBrightness: iconBrightness,
      systemNavigationBarContrastEnforced: false,
    );
  }
}
