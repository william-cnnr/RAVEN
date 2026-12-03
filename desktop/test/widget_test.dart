
import 'package:flutter_test/flutter_test.dart';
import 'package:raven_desktop/main.dart';

void main() {
  testWidgets('RAVEN application starts successfully', (WidgetTester tester) async {
    await tester.pumpWidget(const RavenApp());

    expect(find.byType(RavenApp), findsOneWidget);
  });
}
