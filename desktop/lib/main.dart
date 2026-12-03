
import 'dart:async';
import 'dart:convert';

import 'package:flutter/material.dart';
import 'package:http/http.dart' as http;

import 'chat_page.dart';
import 'pages/memory_page.dart';

const bg = Color(0xFF080D18);
const panel = Color(0xFF111A2B);
const blue = Color(0xFF238BFF);
const cyan = Color(0xFF42D9F5);
const muted = Color(0xFF8492A8);

void main() {
  runApp(const RavenApp());
}

class RavenApp extends StatelessWidget {
  const RavenApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'RAVEN Desktop',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        brightness: Brightness.dark,
        scaffoldBackgroundColor: bg,
        fontFamily: 'Segoe UI',
        colorScheme: const ColorScheme.dark(
          primary: blue,
          surface: panel,
        ),
      ),
      home: const RavenDashboard(),
    );
  }
}

class RavenDashboard extends StatefulWidget {
  const RavenDashboard({super.key});

  @override
  State<RavenDashboard> createState() => _RavenDashboardState();
}

class _RavenDashboardState extends State<RavenDashboard> {
  int selected = 0;
  bool connected = false;
  bool loading = false;

  Map<String, dynamic> status = {};
  Timer? timer;

  final List<String> menus = [
    'Overview',
    'AI Chat',
    'Voice Control',
    'Memory',
    'Security',
    'Settings',
  ];

  final List<IconData> icons = [
    Icons.dashboard_rounded,
    Icons.chat_bubble_outline_rounded,
    Icons.graphic_eq_rounded,
    Icons.psychology_outlined,
    Icons.shield_outlined,
    Icons.settings_outlined,
  ];

  @override
  void initState() {
    super.initState();

    fetchStatus();

    timer = Timer.periodic(
      const Duration(seconds: 10),
      (_) => fetchStatus(),
    );
  }

  @override
  void dispose() {
    timer?.cancel();
    super.dispose();
  }

  Future<void> fetchStatus() async {
    if (loading) return;

    loading = true;

    try {
      final response = await http
          .get(
            Uri.parse('http://127.0.0.1:8000/api/v1/status'),
          )
          .timeout(const Duration(seconds: 5));

      if (response.statusCode == 200) {
        final data = jsonDecode(
          utf8.decode(response.bodyBytes),
        );

        if (mounted) {
          setState(() {
            status = Map<String, dynamic>.from(data);
            connected = status['core'] == 'online';
          });
        }
      } else {
        if (mounted) {
          setState(() {
            connected = false;
          });
        }
      }
    } catch (_) {
      if (mounted) {
        setState(() {
          connected = false;
        });
      }
    } finally {
      loading = false;
    }
  }

  // MAIN LAYOUT
  @override
  Widget build(BuildContext context) {
    return Scaffold(
      body: Row(
        children: [
          sidebar(),
          Expanded(
            child: Column(
              children: [
                topBar(),
                Expanded(
                  child: selected == 0
                      ? overview()
                      : selected == 1
                          ? const ChatPage()
                          : selected == 3
                              ? const MemoryPage()
                              : modulePage(),
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }

  // SIDEBAR
  Widget sidebar() {
    return Container(
      width: 225,
      color: const Color(0xFF0B1220),
      padding: const EdgeInsets.symmetric(
        horizontal: 16,
        vertical: 24,
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              Container(
                width: 42,
                height: 42,
                decoration: BoxDecoration(
                  color: blue.withOpacity(.15),
                  borderRadius: BorderRadius.circular(12),
                  border: Border.all(
                    color: blue.withOpacity(.5),
                  ),
                ),
                child: const Icon(
                  Icons.memory_rounded,
                  color: cyan,
                  size: 26,
                ),
              ),
              const SizedBox(width: 12),
              const Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      'RAVEN',
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: TextStyle(
                        fontSize: 21,
                        fontWeight: FontWeight.bold,
                        letterSpacing: 3,
                      ),
                    ),
                    Text(
                      'AI ASSISTANT',
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: TextStyle(
                        color: muted,
                        fontSize: 9,
                        letterSpacing: 2,
                      ),
                    ),
                  ],
                ),
              ),
            ],
          ),

          const SizedBox(height: 45),

          const Text(
            'MAIN MENU',
            style: TextStyle(
              color: muted,
              fontSize: 10,
              letterSpacing: 2,
            ),
          ),

          const SizedBox(height: 14),

          ...List.generate(menus.length, (index) {
            final active = selected == index;

            return Padding(
              padding: const EdgeInsets.only(bottom: 7),
              child: InkWell(
                borderRadius: BorderRadius.circular(10),
                onTap: () {
                  setState(() {
                    selected = index;
                  });
                },
                child: Container(
                  width: double.infinity,
                  padding: const EdgeInsets.symmetric(
                    horizontal: 13,
                    vertical: 13,
                  ),
                  decoration: BoxDecoration(
                    color: active
                        ? blue.withOpacity(.17)
                        : Colors.transparent,
                    borderRadius: BorderRadius.circular(10),
                    border: active
                        ? Border.all(
                            color: blue.withOpacity(.3),
                          )
                        : null,
                  ),

                  // FIX OVERFLOW SIDEBAR
                  child: Row(
                    children: [
                      Icon(
                        icons[index],
                        size: 19,
                        color: active ? cyan : muted,
                      ),
                      const SizedBox(width: 13),
                      Expanded(
                        child: Text(
                          menus[index],
                          maxLines: 1,
                          overflow: TextOverflow.ellipsis,
                          style: TextStyle(
                            color: active ? Colors.white : muted,
                            fontWeight: active
                                ? FontWeight.w600
                                : FontWeight.normal,
                          ),
                        ),
                      ),
                    ],
                  ),
                ),
              ),
            );
          }),

          const Spacer(),

          Container(
            width: double.infinity,
            padding: const EdgeInsets.all(13),
            decoration: BoxDecoration(
              color: panel,
              borderRadius: BorderRadius.circular(12),
            ),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                const Text(
                  'RAVEN CORE',
                  style: TextStyle(
                    color: muted,
                    fontSize: 10,
                    letterSpacing: 1,
                  ),
                ),
                const SizedBox(height: 9),
                Row(
                  children: [
                    statusDot(connected),
                    const SizedBox(width: 8),
                    Expanded(
                      child: Text(
                        connected ? 'System Online' : 'Disconnected',
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                        style: const TextStyle(fontSize: 12),
                      ),
                    ),
                  ],
                ),
              ],
            ),
          ),

          const SizedBox(height: 12),

          const Text(
            'RAVEN v0.1.0',
            style: TextStyle(
              color: muted,
              fontSize: 10,
            ),
          ),
        ],
      ),
    );
  }

  // TOP BAR
  Widget topBar() {
    return Container(
      height: 76,
      padding: const EdgeInsets.symmetric(horizontal: 28),
      decoration: const BoxDecoration(
        color: Color(0xFF0B1220),
        border: Border(
          bottom: BorderSide(
            color: Color(0xFF202B40),
          ),
        ),
      ),
      child: Row(
        children: [
          Expanded(
            child: Text(
              menus[selected],
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: const TextStyle(
                fontSize: 19,
                fontWeight: FontWeight.w600,
              ),
            ),
          ),

          IconButton(
            tooltip: 'Refresh status',
            onPressed: fetchStatus,
            icon: const Icon(
              Icons.refresh,
              color: muted,
            ),
          ),

          const SizedBox(width: 10),

          statusDot(connected),

          const SizedBox(width: 8),

          Text(
            connected ? 'CONNECTED' : 'OFFLINE',
            style: TextStyle(
              fontSize: 11,
              color: connected ? cyan : Colors.redAccent,
              letterSpacing: 1,
            ),
          ),

          const SizedBox(width: 18),

          const CircleAvatar(
            radius: 17,
            backgroundColor: Color(0xFF1D3556),
            child: Icon(
              Icons.person,
              size: 19,
              color: cyan,
            ),
          ),
        ],
      ),
    );
  }

  // OVERVIEW DASHBOARD
  Widget overview() {
    return SingleChildScrollView(
      padding: const EdgeInsets.all(28),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          const Text(
            'Welcome to RAVEN',
            style: TextStyle(
              fontSize: 28,
              fontWeight: FontWeight.bold,
            ),
          ),

          const SizedBox(height: 7),

          const Text(
            'Your personal AI command center.',
            style: TextStyle(
              color: muted,
              fontSize: 14,
            ),
          ),

          const SizedBox(height: 25),

          Container(
            width: double.infinity,
            padding: const EdgeInsets.all(25),
            decoration: BoxDecoration(
              borderRadius: BorderRadius.circular(18),
              gradient: const LinearGradient(
                colors: [
                  Color(0xFF102B50),
                  Color(0xFF111A2B),
                  Color(0xFF101827),
                ],
              ),
              border: Border.all(
                color: blue.withOpacity(.3),
              ),
            ),
            child: Row(
              children: [
                Expanded(
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      const Text(
                        'RAVEN INTELLIGENCE SYSTEM',
                        style: TextStyle(
                          color: cyan,
                          fontSize: 10,
                          letterSpacing: 2,
                        ),
                      ),

                      const SizedBox(height: 13),

                      const Text(
                        'Always Aware.\nAlways Ready.',
                        style: TextStyle(
                          fontSize: 27,
                          fontWeight: FontWeight.bold,
                          height: 1.35,
                        ),
                      ),

                      const SizedBox(height: 13),

                      Text(
                        connected
                            ? 'RAVEN Core is connected and responding.'
                            : 'Waiting for connection to RAVEN Core.',
                        style: const TextStyle(
                          color: muted,
                          fontSize: 12,
                        ),
                      ),
                    ],
                  ),
                ),

                const SizedBox(width: 15),

                Container(
                  width: 105,
                  height: 105,
                  decoration: BoxDecoration(
                    shape: BoxShape.circle,
                    color: blue.withOpacity(.1),
                    border: Border.all(
                      color: cyan.withOpacity(.55),
                      width: 2,
                    ),
                    boxShadow: [
                      BoxShadow(
                        color: blue.withOpacity(.2),
                        blurRadius: 30,
                      ),
                    ],
                  ),
                  child: const Icon(
                    Icons.memory_rounded,
                    color: cyan,
                    size: 55,
                  ),
                ),
              ],
            ),
          ),

          const SizedBox(height: 25),

          const Text(
            'SYSTEM MODULES',
            style: TextStyle(
              fontSize: 12,
              letterSpacing: 2,
              color: muted,
            ),
          ),

          const SizedBox(height: 15),

          LayoutBuilder(
            builder: (context, constraints) {
              final columns = constraints.maxWidth > 850
                  ? 3
                  : constraints.maxWidth > 520
                      ? 2
                      : 1;

              return GridView.count(
                crossAxisCount: columns,
                shrinkWrap: true,
                physics: const NeverScrollableScrollPhysics(),
                mainAxisSpacing: 13,
                crossAxisSpacing: 13,
                childAspectRatio: 2.1,
                children: [
                  moduleCard(
                    'RAVEN Core',
                    Icons.memory,
                    connected ? 'ONLINE' : 'OFFLINE',
                    connected,
                  ),
                  moduleCard(
                    'AI Engine',
                    Icons.psychology,
                    moduleStatus('ai_engine'),
                    false,
                  ),
                  moduleCard(
                    'Voice Engine',
                    Icons.graphic_eq,
                    moduleStatus('voice_engine'),
                    false,
                  ),
                  moduleCard(
                    'Memory',
                    Icons.storage,
                    moduleStatus('memory'),
                    false,
                  ),
                  moduleCard(
                    'Security',
                    Icons.shield,
                    moduleStatus('security'),
                    false,
                  ),
                  moduleCard(
                    'Desktop Interface',
                    Icons.desktop_windows,
                    'ACTIVE',
                    true,
                  ),
                ],
              );
            },
          ),

          const SizedBox(height: 25),

          const Text(
            'SYSTEM INFORMATION',
            style: TextStyle(
              fontSize: 12,
              letterSpacing: 2,
              color: muted,
            ),
          ),

          const SizedBox(height: 14),

          Container(
            width: double.infinity,
            padding: const EdgeInsets.all(18),
            decoration: BoxDecoration(
              color: panel,
              borderRadius: BorderRadius.circular(14),
              border: Border.all(
                color: const Color(0xFF202B40),
              ),
            ),
            child: Column(
              children: [
                infoRow('System', 'RAVEN AI Assistant'),
                infoRow(
                  'Version',
                  status['version']?.toString() ?? '0.1.0',
                ),
                infoRow('Backend', '127.0.0.1:8000'),
                infoRow(
                  'Connection',
                  connected ? 'Connected' : 'Offline',
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }

  // MODULE STATUS
  String moduleStatus(String key) {
    final value = status[key]?.toString() ?? 'unknown';

    return value.toUpperCase().replaceAll('_', ' ');
  }

  // MODULE CARD
  Widget moduleCard(
    String title,
    IconData icon,
    String value,
    bool active,
  ) {
    return Container(
      padding: const EdgeInsets.all(16),
      decoration: BoxDecoration(
        color: panel,
        borderRadius: BorderRadius.circular(13),
        border: Border.all(
          color: const Color(0xFF202B40),
        ),
      ),
      child: Row(
        children: [
          Container(
            width: 42,
            height: 42,
            decoration: BoxDecoration(
              color: blue.withOpacity(.13),
              borderRadius: BorderRadius.circular(10),
            ),
            child: Icon(
              icon,
              color: cyan,
              size: 22,
            ),
          ),

          const SizedBox(width: 12),

          Expanded(
            child: Column(
              mainAxisAlignment: MainAxisAlignment.center,
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  title,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: const TextStyle(
                    fontWeight: FontWeight.w600,
                    fontSize: 13,
                  ),
                ),

                const SizedBox(height: 5),

                Text(
                  value,
                  maxLines: 1,
                  style: TextStyle(
                    color: active ? cyan : muted,
                    fontSize: 10,
                    letterSpacing: .5,
                  ),
                  overflow: TextOverflow.ellipsis,
                ),
              ],
            ),
          ),

          const SizedBox(width: 8),

          statusDot(active),
        ],
      ),
    );
  }

  // INFORMATION ROW
  Widget infoRow(String label, String value) {
    return Padding(
      padding: const EdgeInsets.symmetric(vertical: 9),
      child: Row(
        children: [
          Expanded(
            child: Text(
              label,
              style: const TextStyle(color: muted),
            ),
          ),
          Flexible(
            child: Text(
              value,
              textAlign: TextAlign.right,
              overflow: TextOverflow.ellipsis,
              maxLines: 1,
              style: const TextStyle(
                fontWeight: FontWeight.w500,
              ),
            ),
          ),
        ],
      ),
    );
  }

  // STATUS INDICATOR
  Widget statusDot(bool active) {
    final color = active
        ? const Color(0xFF36D6A0)
        : Colors.redAccent;

    return Container(
      width: 9,
      height: 9,
      decoration: BoxDecoration(
        color: color,
        shape: BoxShape.circle,
        boxShadow: [
          BoxShadow(
            color: color.withOpacity(.35),
            blurRadius: 7,
          ),
        ],
      ),
    );
  }

  // OTHER MODULE PAGES
  Widget modulePage() {
    final descriptions = [
      '',
      '',
      'Voice recognition and speech output will be developed here.',
      'RAVEN long-term memory management will be developed here.',
      'Owner authentication and security controls will be developed here.',
      'Application configuration will be developed here.',
    ];

    return Center(
      child: Padding(
        padding: const EdgeInsets.all(30),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            Icon(
              icons[selected],
              size: 65,
              color: cyan,
            ),

            const SizedBox(height: 20),

            Text(
              menus[selected],
              style: const TextStyle(
                fontSize: 25,
                fontWeight: FontWeight.bold,
              ),
            ),

            const SizedBox(height: 10),

            Text(
              descriptions[selected],
              textAlign: TextAlign.center,
              style: const TextStyle(color: muted),
            ),

            const SizedBox(height: 20),

            const Text(
              'MODULE UNDER DEVELOPMENT',
              style: TextStyle(
                color: cyan,
                letterSpacing: 2,
                fontSize: 10,
              ),
            ),
          ],
        ),
      ),
    );
  }
}
