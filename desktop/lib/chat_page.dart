
import 'dart:async';
import 'dart:convert';
import 'dart:typed_data';

import 'package:audioplayers/audioplayers.dart';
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
  final AudioPlayer audioPlayer = AudioPlayer();

  final List<_ChatMessage> messages = [
    const _ChatMessage(
      text: 'Hello! I am RAVEN. How can I assist you today?',
      isUser: false,
    ),
  ];

  bool sending = false;
  bool voiceEnabled = true;
  bool generatingVoice = false;

  bool _voiceBridgeConnected = false;
  bool _voiceBridgeStarting = false;
  bool _pollingTranscript = false;

  int _voiceSession = 0;

  Timer? _transcriptPollTimer;
  Timer? _voiceReconnectTimer;

  Completer<void>? _playbackCompleter;

  StreamSubscription<PlayerState>? _playerStateSubscription;
  StreamSubscription<void>? _playerCompleteSubscription;
  StreamSubscription<String>? _playerLogSubscription;

  static const String chatUrl =
      'http://127.0.0.1:8000/api/v1/chat';

  static const String voiceUrl =
      'http://127.0.0.1:8000/api/v1/voice/generate';

  static const String wakeServiceUrl =
      'http://127.0.0.1:8002';

  static const Color panel = Color(0xFF111A2B);
  static const Color blue = Color(0xFF238BFF);
  static const Color cyan = Color(0xFF42D9F5);
  static const Color muted = Color(0xFF8492A8);

  // ============================================================
  // INITIALIZATION
  // ============================================================

  @override
  void initState() {
    super.initState();

    _initializeAudioPlayer();
    _startVoiceBridge();
  }

  void _initializeAudioPlayer() {
    audioPlayer.setPlayerMode(PlayerMode.mediaPlayer);
    audioPlayer.setReleaseMode(ReleaseMode.stop);
    audioPlayer.setVolume(1.0);

    _playerStateSubscription =
        audioPlayer.onPlayerStateChanged.listen((playerState) {
      debugPrint('RAVEN PLAYER STATE: $playerState');
    });

    _playerCompleteSubscription =
        audioPlayer.onPlayerComplete.listen((event) {
      debugPrint('RAVEN AUDIO PLAYBACK COMPLETED');
      _completePlaybackWaiter();
    });

    _playerLogSubscription = audioPlayer.onLog.listen((message) {
      debugPrint('RAVEN AUDIO LOG: $message');
    });
  }

  void _completePlaybackWaiter() {
    final completer = _playbackCompleter;

    if (completer != null && !completer.isCompleted) {
      completer.complete();
    }
  }

  // ============================================================
  // SHERPA ONNX VOICE BRIDGE
  // ============================================================

  Future<void> _startVoiceBridge() async {
    if (_voiceBridgeStarting ||
        _voiceBridgeConnected ||
        !mounted) {
      return;
    }

    _voiceBridgeStarting = true;

    try {
      debugPrint('RAVEN: Connecting to Sherpa Voice Service...');

      final response = await http
          .post(
            Uri.parse('$wakeServiceUrl/listener/start'),
          )
          .timeout(const Duration(seconds: 5));

      if (response.statusCode != 200) {
        throw Exception(
          'Sherpa listener returned ${response.statusCode}',
        );
      }

      _voiceBridgeConnected = true;

      debugPrint('RAVEN SHERPA BRIDGE CONNECTED');
      debugPrint('RAVEN: Waiting for wake word...');

      _transcriptPollTimer?.cancel();

      _transcriptPollTimer = Timer.periodic(
        const Duration(milliseconds: 400),
        (_) => _pollTranscript(),
      );
    } catch (e) {
      _voiceBridgeConnected = false;

      debugPrint('RAVEN SHERPA BRIDGE UNAVAILABLE: $e');

      _voiceReconnectTimer?.cancel();

      _voiceReconnectTimer = Timer(
        const Duration(seconds: 5),
        _startVoiceBridge,
      );
    } finally {
      _voiceBridgeStarting = false;
    }
  }

  // ============================================================
  // POLL TRANSCRIPT
  // ============================================================

  Future<void> _pollTranscript() async {
    if (!mounted ||
        !_voiceBridgeConnected ||
        _pollingTranscript ||
        sending) {
      return;
    }

    _pollingTranscript = true;

    try {
      final response = await http
          .get(
            Uri.parse('$wakeServiceUrl/transcripts/next'),
          )
          .timeout(const Duration(seconds: 5));

      if (response.statusCode != 200) {
        throw Exception(
          'Transcript endpoint returned ${response.statusCode}',
        );
      }

      final decoded = jsonDecode(
        utf8.decode(response.bodyBytes),
      );

      if (decoded is! Map<String, dynamic>) {
        throw Exception('Invalid transcript response format.');
      }

      final data = decoded;

      if (data['available'] != true) {
        return;
      }

      // FIX:
      // Voice Service sends "text".
      // Older implementations may send "transcript".
      final transcript = (
        data['text'] ??
        data['transcript'] ??
        ''
      ).toString().trim();

      if (transcript.isEmpty) {
        debugPrint(
          'RAVEN: Transcript received but text is empty.',
        );
        return;
      }

      if (!mounted || sending) return;

      debugPrint('========================================');
      debugPrint('RAVEN VOICE COMMAND RECEIVED');
      debugPrint('COMMAND: $transcript');
      debugPrint('SENDING COMMAND TO AI BACKEND...');
      debugPrint('========================================');

      await sendMessage(
        overrideText: transcript,
        fromVoice: true,
      );
    } catch (e, stackTrace) {
      debugPrint('RAVEN TRANSCRIPT POLLING ERROR: $e');
      debugPrint('$stackTrace');

      _voiceBridgeConnected = false;

      _transcriptPollTimer?.cancel();

      if (mounted) {
        _startVoiceBridge();
      }
    } finally {
      _pollingTranscript = false;
    }
  }

  // ============================================================
  // VOICE SERVICE NOTIFICATIONS
  // ============================================================

  Future<void> _pauseVoiceListener() async {
    try {
      final response = await http
          .post(
            Uri.parse('$wakeServiceUrl/assistant/pause'),
          )
          .timeout(const Duration(seconds: 3));

      if (response.statusCode != 200) {
        debugPrint(
          'RAVEN LISTENER PAUSE FAILED: ${response.statusCode}',
        );
      } else {
        debugPrint('RAVEN LISTENER PAUSED');
      }
    } catch (e) {
      debugPrint('RAVEN LISTENER PAUSE ERROR: $e');
    }
  }

  Future<void> _notifyAssistantSpeaking() async {
    try {
      final response = await http
          .post(
            Uri.parse('$wakeServiceUrl/assistant/speaking'),
          )
          .timeout(const Duration(seconds: 3));

      debugPrint(
        'RAVEN SPEAKING STATUS: ${response.statusCode}',
      );
    } catch (e) {
      debugPrint('RAVEN SPEAKING NOTIFICATION ERROR: $e');
    }
  }

  Future<void> _notifyAssistantComplete() async {
    try {
      final response = await http
          .post(
            Uri.parse('$wakeServiceUrl/assistant/complete'),
          )
          .timeout(const Duration(seconds: 5));

      if (response.statusCode == 200) {
        debugPrint(
          'RAVEN COMPLETE: Returning to wake-word standby.',
        );
      } else {
        debugPrint(
          'RAVEN COMPLETE FAILED: ${response.statusCode}',
        );
      }
    } catch (e) {
      debugPrint('RAVEN COMPLETE NOTIFICATION ERROR: $e');
    }
  }

  // ============================================================
  // SEND MESSAGE TO AI BACKEND
  // ============================================================

  Future<void> sendMessage({
    String? overrideText,
    bool fromVoice = false,
  }) async {
    final text = (overrideText ?? controller.text).trim();

    if (text.isEmpty || sending) return;

    if (overrideText == null) {
      controller.clear();
    }

    setState(() {
      messages.add(
        _ChatMessage(
          text: text,
          isUser: true,
        ),
      );

      sending = true;
    });

    scrollToBottom();

    debugPrint('RAVEN: Processing message: $text');

    try {
      // Stop microphone recognition while AI is processing.
      await _pauseVoiceListener();

      debugPrint('RAVEN: Sending request to AI Backend...');

      final response = await http
          .post(
            Uri.parse(chatUrl),
            headers: {
              'Content-Type': 'application/json; charset=UTF-8',
            },
            body: jsonEncode({
              'message': text,
            }),
          )
          .timeout(const Duration(seconds: 120));

      debugPrint(
        'RAVEN BACKEND HTTP STATUS: ${response.statusCode}',
      );

      if (response.statusCode != 200) {
        throw Exception(
          'Backend returned HTTP ${response.statusCode}: '
          '${response.body}',
        );
      }

      final decoded = jsonDecode(
        utf8.decode(response.bodyBytes),
      );

      if (decoded is! Map<String, dynamic>) {
        throw Exception('Invalid AI Backend response format.');
      }

      final reply = (
        decoded['reply'] ?? 'No response received.'
      ).toString();

      if (!mounted) return;

      debugPrint('RAVEN AI RESPONSE RECEIVED');
      debugPrint('RAVEN RESPONSE LENGTH: ${reply.length}');

      final currentSession = _voiceSession;

      Uint8List? audioBytes;
      String? voiceError;

      // ========================================================
      // KOKORO VOICE GENERATION
      // ========================================================

      if (voiceEnabled && reply.trim().isNotEmpty) {
        if (reply.length > 2000) {
          voiceError =
              'Response is too long for the current voice limit.';
        } else {
          setState(() {
            generatingVoice = true;
          });

          try {
            debugPrint('RAVEN: Generating Kokoro voice...');

            audioBytes = await generateVoice(reply);

            debugPrint(
              'RAVEN AUDIO RECEIVED: ${audioBytes.length} bytes',
            );
          } catch (e, stackTrace) {
            voiceError = e.toString();

            debugPrint('RAVEN VOICE GENERATION ERROR: $e');
            debugPrint('$stackTrace');
          }

          if (!mounted) return;
        }
      }

      // ========================================================
      // DISPLAY AI RESPONSE
      // ========================================================

      setState(() {
        messages.add(
          _ChatMessage(
            text: reply,
            isUser: false,
          ),
        );

        generatingVoice = false;
      });

      scrollToBottom();

      // ========================================================
      // PLAY KOKORO AUDIO
      // ========================================================

      if (audioBytes != null &&
          audioBytes.isNotEmpty &&
          voiceEnabled &&
          currentSession == _voiceSession) {
        debugPrint('RAVEN: Starting voice playback...');

        await playRavenAudio(
          audioBytes,
          currentSession,
        );
      } else if (voiceError != null &&
          voiceEnabled &&
          mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(
            content: Text(
              'RAVEN Voice unavailable: $voiceError',
            ),
            duration: const Duration(seconds: 4),
          ),
        );
      }

      debugPrint('RAVEN: Command processing finished.');
    } catch (e, stackTrace) {
      debugPrint('RAVEN CHAT ERROR: $e');
      debugPrint('$stackTrace');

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

      scrollToBottom();
    } finally {
      // Resume wake-word detection after processing and playback.
      await _notifyAssistantComplete();

      if (mounted) {
        setState(() {
          sending = false;
          generatingVoice = false;
        });

        scrollToBottom();
      }
    }
  }

  // ============================================================
  // GENERATE KOKORO VOICE
  // ============================================================

  Future<Uint8List> generateVoice(String text) async {
    if (text.trim().isEmpty) {
      throw Exception('Text cannot be empty.');
    }

    if (text.length > 2000) {
      throw Exception(
        'Response exceeds the 2000-character voice limit.',
      );
    }

    final response = await http
        .post(
          Uri.parse(voiceUrl),
          headers: {
            'Content-Type': 'application/json; charset=UTF-8',
          },
          body: jsonEncode({
            'text': text,
          }),
        )
        .timeout(const Duration(seconds: 180));

    if (response.statusCode != 200) {
      throw Exception(
        'Voice server error: ${response.statusCode}',
      );
    }

    if (response.bodyBytes.isEmpty) {
      throw Exception(
        'Voice server returned empty audio.',
      );
    }

    final bytes = response.bodyBytes;

    validateWav(bytes);

    return bytes;
  }

  // ============================================================
  // VALIDATE WAV
  // ============================================================

  void validateWav(Uint8List bytes) {
    if (bytes.length < 44) {
      throw Exception(
        'WAV file is too small: ${bytes.length} bytes',
      );
    }

    final riff = String.fromCharCodes(
      bytes.sublist(0, 4),
    );

    final wave = String.fromCharCodes(
      bytes.sublist(8, 12),
    );

    debugPrint('RAVEN WAV SIZE: ${bytes.length} bytes');
    debugPrint('RAVEN WAV SIGNATURE: $riff / $wave');

    if (riff != 'RIFF' || wave != 'WAVE') {
      throw Exception(
        'Invalid WAV format. Received: $riff / $wave',
      );
    }

    final byteData = ByteData.sublistView(bytes);

    final channels = byteData.getUint16(
      22,
      Endian.little,
    );

    final sampleRate = byteData.getUint32(
      24,
      Endian.little,
    );

    if (channels == 0 || sampleRate == 0) {
      throw Exception(
        'Invalid WAV audio parameters.',
      );
    }
  }

  // ============================================================
  // PLAY AUDIO
  // ============================================================

  Future<void> playRavenAudio(
    Uint8List bytes,
    int session,
  ) async {
    Completer<void>? localCompleter;

    try {
      if (!mounted ||
          !voiceEnabled ||
          session != _voiceSession) {
        return;
      }

      validateWav(bytes);

      await audioPlayer.stop();

      if (!mounted ||
          !voiceEnabled ||
          session != _voiceSession) {
        return;
      }

      await _notifyAssistantSpeaking();

      localCompleter = Completer<void>();
      _playbackCompleter = localCompleter;

      await audioPlayer.play(
        BytesSource(
          bytes,
          mimeType: 'audio/wav',
        ),
        volume: 1.0,
      );

      debugPrint('RAVEN AUDIO PLAY COMMAND SENT');

      // Wait until playback actually completes.
      await localCompleter.future.timeout(
        const Duration(minutes: 4),
      );
    } catch (e, stackTrace) {
      debugPrint('RAVEN AUDIO PLAYBACK ERROR: $e');
      debugPrint('$stackTrace');

      if (mounted && voiceEnabled) {
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(
            content: Text(
              'Unable to play RAVEN Voice: $e',
            ),
            duration: const Duration(seconds: 5),
          ),
        );
      }
    } finally {
      if (identical(
        _playbackCompleter,
        localCompleter,
      )) {
        _playbackCompleter = null;
      }
    }
  }

  // ============================================================
  // VOICE ON / OFF
  // ============================================================

  Future<void> toggleVoice() async {
    final newValue = !voiceEnabled;

    setState(() {
      voiceEnabled = newValue;
    });

    if (!newValue) {
      _voiceSession++;

      _completePlaybackWaiter();

      await audioPlayer.stop();

      if (!mounted) return;

      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(
          content: Text(
            'RAVEN Voice disabled. '
            'Text chat and voice commands remain active.',
          ),
          duration: Duration(seconds: 2),
        ),
      );
    } else {
      if (!mounted) return;

      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(
          content: Text('RAVEN Voice enabled.'),
          duration: Duration(seconds: 2),
        ),
      );
    }
  }

  // ============================================================
  // SCROLL
  // ============================================================

  void scrollToBottom() {
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (!mounted || !scrollController.hasClients) {
        return;
      }

      scrollController.animateTo(
        scrollController.position.maxScrollExtent,
        duration: const Duration(milliseconds: 300),
        curve: Curves.easeOut,
      );
    });
  }

  // ============================================================
  // MARKDOWN
  // ============================================================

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
            color: Color(0xFF30415D),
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
          color: Color(0xFF35445B),
          width: 0.7,
        ),
        tableCellsPadding: const EdgeInsets.all(9),
        pPadding: const EdgeInsets.only(bottom: 10),
        h1Padding: const EdgeInsets.only(
          bottom: 8,
          top: 10,
        ),
        h2Padding: const EdgeInsets.only(
          bottom: 8,
          top: 10,
        ),
        h3Padding: const EdgeInsets.only(
          bottom: 6,
          top: 8,
        ),
        listIndent: 22,
      ),
    );
  }

  // ============================================================
  // CHAT MESSAGE UI
  // ============================================================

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
                ? Colors.redAccent.withValues(alpha: 0.5)
                : message.isUser
                    ? blue.withValues(alpha: 0.4)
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

  // ============================================================
  // DISPOSE
  // ============================================================

  @override
  void dispose() {
    _voiceSession++;

    _transcriptPollTimer?.cancel();
    _voiceReconnectTimer?.cancel();

    _completePlaybackWaiter();

    _playerStateSubscription?.cancel();
    _playerCompleteSubscription?.cancel();
    _playerLogSubscription?.cancel();

    controller.dispose();
    scrollController.dispose();
    audioPlayer.dispose();

    super.dispose();
  }

  // ============================================================
  // MAIN UI
  // ============================================================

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
                  color: blue.withValues(alpha: 0.15),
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
              IconButton(
                tooltip: voiceEnabled
                    ? 'Turn RAVEN Voice OFF'
                    : 'Turn RAVEN Voice ON',
                onPressed: toggleVoice,
                icon: Icon(
                  voiceEnabled
                      ? Icons.volume_up_rounded
                      : Icons.volume_off_rounded,
                  color: voiceEnabled ? cyan : muted,
                  size: 22,
                ),
              ),
              const SizedBox(width: 5),
              if (generatingVoice)
                const SizedBox(
                  width: 13,
                  height: 13,
                  child: CircularProgressIndicator(
                    strokeWidth: 2,
                    color: cyan,
                  ),
                )
              else
                Icon(
                  Icons.circle,
                  size: 9,
                  color: voiceEnabled
                      ? const Color(0xFF36D6A0)
                      : muted,
                ),
              const SizedBox(width: 7),
              Text(
                voiceEnabled ? 'VOICE ON' : 'VOICE OFF',
                style: TextStyle(
                  color: voiceEnabled ? cyan : muted,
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
                return Padding(
                  padding: const EdgeInsets.only(
                    top: 15,
                    bottom: 20,
                  ),
                  child: Row(
                    children: [
                      const SizedBox(
                        width: 14,
                        height: 14,
                        child: CircularProgressIndicator(
                          strokeWidth: 2,
                          color: cyan,
                        ),
                      ),
                      const SizedBox(width: 10),
                      Text(
                        generatingVoice
                            ? 'RAVEN is preparing voice...'
                            : 'RAVEN is thinking...',
                        style: const TextStyle(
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
                onPressed: sending
                    ? null
                    : () => sendMessage(),
                style: IconButton.styleFrom(
                  backgroundColor: blue,
                  disabledBackgroundColor: const Color(0xFF26344B),
                  foregroundColor: Colors.white,
                  padding: const EdgeInsets.all(16),
                  shape: RoundedRectangleBorder(
                    borderRadius: BorderRadius.circular(12),
                  ),
                ),
                icon: const Icon(
                  Icons.send_rounded,
                ),
              ),
            ],
          ),
        ),
      ],
    );
  }
}
