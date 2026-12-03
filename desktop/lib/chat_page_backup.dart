
import 'dart:convert';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_markdown/flutter_markdown.dart';
import 'package:markdown/markdown.dart' as md;
import 'package:http/http.dart' as http;

class ChatPage extends StatefulWidget {
  const ChatPage({super.key});

  @override
  State<ChatPage> createState() => _ChatPageState();
}

class _ChatMessage {
  final String text;
  final bool isUser;
  final bool isError;

  const _ChatMessage({
    required this.text,
    required this.isUser,
    this.isError = false,
  });
}

class _ChatPageState extends State<ChatPage> {
  final TextEditingController controller = TextEditingController();
  final ScrollController scrollController = ScrollController();

  final List<_ChatMessage> messages = [
    const _ChatMessage(
      text: 'Hello! I am RAVEN. How can I assist you today?',
      isUser: false,
    ),
  ];

  bool sending = false;

  static const Color background = Color(0xFF080D18);
  static const Color panel = Color(0xFF111A2B);
  static const Color blue = Color(0xFF238BFF);
  static const Color cyan = Color(0xFF42D9F5);
  static const Color muted = Color(0xFF8492A8);

  Future<void> sendMessage() async {
    final text = controller.text.trim();

    if (text.isEmpty || sending) return;

    controller.clear();

    setState(() {
      messages.add(
        _ChatMessage(text: text, isUser: true),
      );
      sending = true;
    });

    scrollToBottom();

    try {
      final response = await http
          .post(
            Uri.parse('http://127.0.0.1:8000/api/v1/chat'),
            headers: {
              'Content-Type': 'application/json; charset=UTF-8',
            },
            body: jsonEncode({
              'message': text,
            }),
          )
          .timeout(const Duration(seconds: 120));

      if (response.statusCode == 200) {
        final data = jsonDecode(
          utf8.decode(response.bodyBytes),
        );

        if (!mounted) return;

        setState(() {
          messages.add(
            _ChatMessage(
              text: (data['reply'] ?? 'No response received.').toString(),
              isUser: false,
            ),
          );
        });
      } else {
        throw Exception('Server error: ${response.statusCode}');
      }
    } catch (e) {
      if (!mounted) return;

      setState(() {
        messages.add(
          _ChatMessage(
            text: 'Unable to connect to RAVEN Core.\n\n'
                'Please make sure the backend is running.\n\n'
                'Error: $e',
            isUser: false,
            isError: true,
          ),
        );
      });
    } finally {
      if (mounted) {
        setState(() => sending = false);
        scrollToBottom();
      }
    }
  }

  void scrollToBottom() {
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (!mounted || !scrollController.hasClients) return;

      scrollController.animateTo(
        scrollController.position.maxScrollExtent,
        duration: const Duration(milliseconds: 300),
        curve: Curves.easeOut,
      );
    });
  }

  Widget buildMarkdown(String text) {
    return MarkdownBody(
      data: text,
      selectable: true,
      softLineBreak: true,
      extensionSet: md.ExtensionSet.gitHubWeb,
      styleSheet: MarkdownStyleSheet(
        p: const TextStyle(
          color: Colors.white,
          fontSize: 13,
          height: 1.7,
        ),
        h1: const TextStyle(
          color: Colors.white,
          fontSize: 22,
          fontWeight: FontWeight.bold,
          height: 1.5,
        ),
        h2: const TextStyle(
          color: Colors.white,
          fontSize: 19,
          fontWeight: FontWeight.bold,
          height: 1.5,
        ),
        h3: const TextStyle(
          color: cyan,
          fontSize: 16,
          fontWeight: FontWeight.bold,
          height: 1.5,
        ),
        h4: const TextStyle(
          color: Colors.white,
          fontSize: 14,
          fontWeight: FontWeight.bold,
        ),
        strong: const TextStyle(
          color: Colors.white,
          fontWeight: FontWeight.bold,
        ),
        em: const TextStyle(
          color: Colors.white70,
          fontStyle: FontStyle.italic,
        ),
        a: const TextStyle(
          color: cyan,
          decoration: TextDecoration.underline,
        ),
        listBullet: const TextStyle(
          color: cyan,
          fontSize: 13,
        ),
        blockquote: const TextStyle(
          color: Color(0xFFB9C9DF),
          fontSize: 13,
          height: 1.6,
        ),
        blockquoteDecoration: BoxDecoration(
          color: const Color(0xFF1A2B43),
          borderRadius: BorderRadius.circular(6),
          border: const Border(
            left: BorderSide(
              color: cyan,
              width: 3,
            ),
          ),
        ),
        code: const TextStyle(
          color: cyan,
          fontSize: 12,
          fontFamily: 'Consolas',
          backgroundColor: Color(0xFF080D18),
        ),
        codeblockPadding: const EdgeInsets.all(14),
        codeblockDecoration: BoxDecoration(
          color: const Color(0xFF080D18),
          borderRadius: BorderRadius.circular(9),
          border: Border.all(
            color: const Color(0xFF30415D),
          ),
        ),
        horizontalRuleDecoration: const BoxDecoration(
          border: Border(
            top: BorderSide(
              color: Color(0xFF35445B),
              width: 1,
            ),
          ),
        ),
        tableHead: const TextStyle(
          color: cyan,
          fontWeight: FontWeight.bold,
          fontSize: 12,
        ),
        tableBody: const TextStyle(
          color: Colors.white,
          fontSize: 12,
          height: 1.5,
        ),
        tableBorder: TableBorder.all(
          color: const Color(0xFF35445B),
          width: 0.7,
        ),
        tableCellsPadding: const EdgeInsets.all(9),
        pPadding: const EdgeInsets.only(bottom: 10),
        h1Padding: const EdgeInsets.only(bottom: 8, top: 10),
        h2Padding: const EdgeInsets.only(bottom: 8, top: 10),
        h3Padding: const EdgeInsets.only(bottom: 6, top: 8),
        listIndent: 22,
      ),
    );
  }

  Widget buildMessage(_ChatMessage message) {
    return Align(
      alignment: message.isUser
          ? Alignment.centerRight
          : Alignment.centerLeft,
      child: Container(
        constraints: const BoxConstraints(
          maxWidth: 680,
        ),
        margin: const EdgeInsets.only(bottom: 16),
        padding: const EdgeInsets.all(16),
        decoration: BoxDecoration(
          color: message.isUser
              ? const Color(0xFF173A68)
              : panel,
          borderRadius: BorderRadius.circular(14),
          border: Border.all(
            color: message.isError
                ? Colors.redAccent.withOpacity(.5)
                : message.isUser
                    ? blue.withOpacity(.4)
                    : const Color(0xFF26344B),
          ),
        ),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            if (!message.isUser && !message.isError)
              Padding(
                padding: const EdgeInsets.only(bottom: 10),
                child: Row(
                  children: [
                    const Icon(
                      Icons.memory_rounded,
                      color: cyan,
                      size: 16,
                    ),
                    const SizedBox(width: 7),
                    const Text(
                      'RAVEN',
                      style: TextStyle(
                        color: cyan,
                        fontSize: 10,
                        fontWeight: FontWeight.bold,
                        letterSpacing: 1,
                      ),
                    ),
                    const Spacer(),
                    IconButton(
                      tooltip: 'Copy response',
                      onPressed: () {
                        Clipboard.setData(
                          ClipboardData(text: message.text),
                        );
                        ScaffoldMessenger.of(context).showSnackBar(
                          const SnackBar(
                            content: Text('Response copied.'),
                            duration: Duration(seconds: 2),
                          ),
                        );
                      },
                      icon: const Icon(
                        Icons.copy_rounded,
                        color: muted,
                        size: 15,
                      ),
                      visualDensity: VisualDensity.compact,
                    ),
                  ],
                ),
              ),
            if (message.isError)
              Text(
                message.text,
                style: const TextStyle(
                  color: Colors.redAccent,
                  fontSize: 13,
                  height: 1.6,
                ),
              )
            else
              buildMarkdown(message.text),
          ],
        ),
      ),
    );
  }

  @override
  void dispose() {
    controller.dispose();
    scrollController.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return Column(
      children: [
        Container(
          padding: const EdgeInsets.symmetric(
            horizontal: 24,
            vertical: 16,
          ),
          decoration: const BoxDecoration(
            border: Border(
              bottom: BorderSide(
                color: Color(0xFF202B40),
              ),
            ),
          ),
          child: Row(
            children: [
              Container(
                width: 42,
                height: 42,
                decoration: BoxDecoration(
                  color: blue.withOpacity(.15),
                  borderRadius: BorderRadius.circular(12),
                ),
                child: const Icon(
                  Icons.memory_rounded,
                  color: cyan,
                ),
              ),
              const SizedBox(width: 12),
              const Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      'RAVEN Assistant',
                      style: TextStyle(
                        fontSize: 15,
                        fontWeight: FontWeight.bold,
                      ),
                    ),
                    SizedBox(height: 4),
                    Text(
                      'Development mode',
                      style: TextStyle(
                        color: muted,
                        fontSize: 11,
                      ),
                    ),
                  ],
                ),
              ),
              const Icon(
                Icons.circle,
                size: 9,
                color: Color(0xFF36D6A0),
              ),
              const SizedBox(width: 7),
              const Text(
                'CORE CONNECTED',
                style: TextStyle(
                  color: cyan,
                  fontSize: 10,
                  letterSpacing: 1,
                ),
              ),
            ],
          ),
        ),

        Expanded(
          child: ListView.builder(
            controller: scrollController,
            padding: const EdgeInsets.all(24),
            itemCount: messages.length + (sending ? 1 : 0),
            itemBuilder: (context, index) {
              if (index == messages.length) {
                return const Padding(
                  padding: EdgeInsets.only(
                    top: 15,
                    bottom: 20,
                  ),
                  child: Row(
                    children: [
                      SizedBox(
                        width: 14,
                        height: 14,
                        child: CircularProgressIndicator(
                          strokeWidth: 2,
                          color: cyan,
                        ),
                      ),
                      SizedBox(width: 10),
                      Text(
                        'RAVEN is thinking...',
                        style: TextStyle(
                          color: muted,
                          fontSize: 12,
                        ),
                      ),
                    ],
                  ),
                );
              }

              return buildMessage(messages[index]);
            },
          ),
        ),

        Container(
          padding: const EdgeInsets.all(18),
          decoration: const BoxDecoration(
            color: Color(0xFF0B1220),
            border: Border(
              top: BorderSide(
                color: Color(0xFF202B40),
              ),
            ),
          ),
          child: Row(
            children: [
              Expanded(
                child: TextField(
                  controller: controller,
                  enabled: !sending,
                  onSubmitted: (_) => sendMessage(),
                  minLines: 1,
                  maxLines: 5,
                  style: const TextStyle(
                    fontSize: 13,
                    color: Colors.white,
                  ),
                  decoration: InputDecoration(
                    hintText: 'Message RAVEN...',
                    hintStyle: const TextStyle(
                      color: muted,
                    ),
                    filled: true,
                    fillColor: panel,
                    contentPadding: const EdgeInsets.symmetric(
                      horizontal: 18,
                      vertical: 17,
                    ),
                    border: OutlineInputBorder(
                      borderRadius: BorderRadius.circular(12),
                      borderSide: BorderSide.none,
                    ),
                  ),
                ),
              ),
              const SizedBox(width: 12),
              IconButton(
                onPressed: sending ? null : sendMessage,
                style: IconButton.styleFrom(
                  backgroundColor: blue,
                  disabledBackgroundColor: const Color(0xFF26344B),
                  foregroundColor: Colors.white,
                  padding: const EdgeInsets.all(16),
                  shape: RoundedRectangleBorder(
                    borderRadius: BorderRadius.circular(12),
                  ),
                ),
                icon: const Icon(Icons.send_rounded),
              ),
            ],
          ),
        ),
      ],
    );
  }
}
