import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/app_constants.dart';
import 'package:ferrislm_app/src/core/widgets/brand_icon.dart';

void main() {
  group('BrandIcon and BrandLogo Widget Tests', () {
    testWidgets('BrandIcon renders with specified size and semantics', (
      tester,
    ) async {
      await tester.pumpWidget(
        const MaterialApp(
          home: Scaffold(
            body: Center(child: BrandIcon(size: 48.0, showGlow: true)),
          ),
        ),
      );
      await tester.pump();

      expect(find.byType(BrandIcon), findsOneWidget);
      expect(find.byType(Image), findsOneWidget);

      final imageFinder = find.byType(Image);
      final imageWidget = tester.widget<Image>(imageFinder);
      expect(imageWidget.width, equals(48.0));
      expect(imageWidget.height, equals(48.0));
      expect(imageWidget.semanticLabel, equals('FerrisLM Mascot Icon'));
    });

    testWidgets('BrandLogo renders horizontal banner with dimensions', (
      tester,
    ) async {
      await tester.pumpWidget(
        const MaterialApp(
          home: Scaffold(
            body: Center(child: BrandLogo(width: 240.0, height: 60.0)),
          ),
        ),
      );
      await tester.pump();

      expect(find.byType(BrandLogo), findsOneWidget);
      expect(find.byType(Image), findsOneWidget);

      final logoFinder = find.byType(Image);
      final logoWidget = tester.widget<Image>(logoFinder);
      expect(logoWidget.width, equals(240.0));
      expect(logoWidget.height, equals(60.0));
      expect(logoWidget.semanticLabel, equals('FerrisLM Logo Banner'));
    });

    testWidgets('AppConstants defines valid brand asset paths', (tester) async {
      expect(
        AppConstants.brandIconAsset,
        equals('assets/brand/ferrislm-icon.png'),
      );
      expect(
        AppConstants.brandLogoAsset,
        equals('assets/brand/ferrislm-logo.png'),
      );
      expect(
        AppConstants.brandIconSvgAsset,
        equals('assets/brand/ferrislm-icon.svg'),
      );
      expect(
        AppConstants.brandLogoSvgAsset,
        equals('assets/brand/ferrislm-logo.svg'),
      );
    });
  });
}
