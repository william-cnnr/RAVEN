
import 'dart:async';
import 'dart:convert';

import 'package:flutter/material.dart';
import 'package:http/http.dart' as http;

// =========================================================
// RAVEN THEME
// =========================================================

const ravenBg = Color(0xFF080D18);
const ravenPanel = Color(0xFF111A2B);
const ravenBlue = Color(0xFF238BFF);
const ravenCyan = Color(0xFF42D9F5);
const ravenMuted = Color(0xFF8492A8);

// =========================================================
// MEMORY PAGE
// =========================================================

class MemoryPage extends StatefulWidget {
  const MemoryPage({super.key});

  @override
  State<MemoryPage> createState() => _MemoryPageState();
}

class _MemoryPageState extends State<MemoryPage> {
  static const String baseUrl =
      'http://127.0.0.1:8000/api/v1/memory';

  List<Map<String, dynamic>> memories = [];
  List<Map<String, dynamic>> duplicatePairs = [];

  bool loading = true;
  bool busy = false;
  bool scanningDuplicates = false;

  String searchQuery = '';
  String selectedCategory = 'all';

  double duplicateThreshold = 0.85;
  int duplicateMemoryCount = 0;
  int duplicateComparisonCount = 0;
  String duplicateModel = 'nomic-embed-text';

  final TextEditingController searchController =
      TextEditingController();

  Timer? searchDebounce;

  final List<String> categories = [
    'all',
    'personal',
    'projects',
    'education',
    'preferences',
    'goals',
    'general',
  ];

  @override
  void initState() {
    super.initState();
    fetchMemories();
  }

  @override
  void dispose() {
    searchDebounce?.cancel();
    searchController.dispose();
    super.dispose();
  }

  // =========================================================
  // HTTP HELPERS
  // =========================================================

  Map<String, dynamic> decodeResponse(http.Response response) {
    final decoded = jsonDecode(
      utf8.decode(response.bodyBytes),
    );

    if (decoded is! Map<String, dynamic>) {
      throw Exception('Respons server tidak valid.');
    }

    return decoded;
  }

  String getErrorMessage(
    http.Response response, {
    String fallback = 'Terjadi kesalahan.',
  }) {
    try {
      final data = decodeResponse(response);
      final detail = data['detail'];

      if (detail is String && detail.isNotEmpty) {
        return detail;
      }

      if (detail is List) {
        return detail
            .map((item) => item['msg'] ?? item.toString())
            .join(', ');
      }

      return data['message']?.toString() ?? fallback;
    } catch (_) {
      return fallback;
    }
  }

  void showMessage(
    String message, {
    bool error = false,
  }) {
    if (!mounted) return;

    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        content: Text(message),
        backgroundColor: error
            ? Colors.redAccent
            : const Color(0xFF167B68),
        behavior: SnackBarBehavior.floating,
      ),
    );
  }

  Future<http.Response> sendRequest(
    Future<http.Response> request, {
    int timeoutSeconds = 15,
  }) {
    return request.timeout(
      Duration(seconds: timeoutSeconds),
    );
  }

  // =========================================================
  // FETCH MEMORIES
  // =========================================================

  Future<void> fetchMemories({
    bool showLoading = true,
  }) async {
    if (!mounted) return;

    if (showLoading) {
      setState(() {
        loading = true;
      });
    }

    try {
      final query = searchQuery.trim();
      final Uri uri;

      if (query.isNotEmpty) {
        uri = Uri.parse('$baseUrl/search').replace(
          queryParameters: {
            'q': query,
            'limit': '100',
          },
        );
      } else {
        uri = Uri.parse(baseUrl).replace(
          queryParameters: {
            'limit': '100',
          },
        );
      }

      final response = await sendRequest(
        http.get(uri),
      );

      if (response.statusCode != 200) {
        throw Exception(
          'Server ${response.statusCode}: '
          '${getErrorMessage(response)}',
        );
      }

      final data = decodeResponse(response);

      final items = query.isNotEmpty
          ? data['results']
          : data['memories'];

      if (items is! List) {
        throw Exception(
          'Daftar memori dari server tidak valid.',
        );
      }

      final loadedMemories = items
          .whereType<Map>()
          .map(
            (item) => Map<String, dynamic>.from(item),
          )
          .toList();

      if (!mounted) return;

      setState(() {
        memories = loadedMemories;
      });
    } catch (error) {
      showMessage(
        'Gagal memuat memori: $error',
        error: true,
      );
    } finally {
      if (mounted) {
        setState(() {
          loading = false;
        });
      }
    }
  }

  // =========================================================
  // DUPLICATE DETECTION
  // =========================================================

  Future<void> scanDuplicates({
    bool showLoading = true,
  }) async {
    if (scanningDuplicates || busy) return;

    setState(() {
      scanningDuplicates = true;
    });

    try {
      final uri = Uri.parse(
        '$baseUrl/duplicates',
      ).replace(
        queryParameters: {
          'min_similarity':
              duplicateThreshold.toStringAsFixed(2),
          'limit': '100',
        },
      );

      final response = await sendRequest(
        http.get(uri),
        timeoutSeconds: 30,
      );

      if (response.statusCode != 200) {
        throw Exception(
          getErrorMessage(
            response,
            fallback: 'Gagal mendeteksi duplikat.',
          ),
        );
      }

      final data = decodeResponse(response);
      final items = data['duplicates'];

      if (items is! List) {
        throw Exception('Data duplikat tidak valid.');
      }

      final results = items
          .whereType<Map>()
          .map(
            (item) => Map<String, dynamic>.from(item),
          )
          .toList();

      if (!mounted) return;

      setState(() {
        duplicatePairs = results;

        duplicateMemoryCount =
            (data['total_memories_with_embeddings'] as num?)
                    ?.toInt() ??
                0;

        duplicateComparisonCount =
            (data['total_comparisons'] as num?)?.toInt() ?? 0;

        duplicateModel =
            data['model']?.toString() ?? 'nomic-embed-text';
      });

      if (showLoading) {
        showMessage(
          results.isEmpty
              ? 'Tidak ditemukan kandidat duplikat.'
              : '${results.length} pasangan kandidat duplikat ditemukan.',
        );
      }
    } catch (error) {
      showMessage(
        'Pemindaian duplikat gagal: $error',
        error: true,
      );
    } finally {
      if (mounted) {
        setState(() {
          scanningDuplicates = false;
        });
      }
    }
  }

  // =========================================================
  // REVIEW DUPLICATE PAIR
  // =========================================================

  Future<void> reviewDuplicatePair({
    required int memoryAId,
    required int memoryBId,
    required String action,
  }) async {
    if (busy) return;

    setState(() {
      busy = true;
    });

    try {
      final response = await sendRequest(
        http.post(
          Uri.parse('$baseUrl/duplicates/review'),
          headers: {
            'Content-Type': 'application/json',
          },
          body: jsonEncode({
            'memory_a_id': memoryAId,
            'memory_b_id': memoryBId,
            'action': action,
          }),
        ),
      );

      if (response.statusCode != 200) {
        throw Exception(
          getErrorMessage(
            response,
            fallback: 'Gagal menyimpan hasil peninjauan.',
          ),
        );
      }

      final data = decodeResponse(response);

      showMessage(
        data['message']?.toString() ??
            'Peninjauan duplikat berhasil disimpan.',
      );

      await fetchMemories(showLoading: false);
      await scanDuplicates(showLoading: false);
    } catch (error) {
      showMessage(
        'Gagal meninjau duplikat: $error',
        error: true,
      );
    } finally {
      if (mounted) {
        setState(() {
          busy = false;
        });
      }
    }
  }

  // =========================================================
  // DUPLICATE DETAILS
  // =========================================================

  Future<void> openDuplicateDetails(
    Map<String, dynamic> pair,
  ) async {
    if (busy) return;

    final memoryA =
        Map<String, dynamic>.from(pair['memory_a'] as Map);

    final memoryB =
        Map<String, dynamic>.from(pair['memory_b'] as Map);

    final memoryAId = (memoryA['id'] as num).toInt();
    final memoryBId = (memoryB['id'] as num).toInt();

    final contentA = memoryA['content']?.toString() ?? '';
    final contentB = memoryB['content']?.toString() ?? '';

    final mergedController = TextEditingController(
      text: contentA == contentB
          ? contentA
          : '$contentA\n\n$contentB',
    );

    final similarity =
        (pair['similarity_percent'] as num?)?.toDouble() ?? 0;

    await showDialog<void>(
      context: context,
      barrierDismissible: false,
      builder: (dialogContext) {
        return AlertDialog(
          backgroundColor: ravenPanel,
          title: const Row(
            children: [
              Icon(
                Icons.content_copy_rounded,
                color: ravenCyan,
              ),
              SizedBox(width: 10),
              Expanded(
                child: Text(
                  'Perbandingan Memori',
                  style: TextStyle(fontSize: 18),
                ),
              ),
            ],
          ),
          content: SizedBox(
            width: 650,
            child: SingleChildScrollView(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Container(
                    padding: const EdgeInsets.all(13),
                    decoration: BoxDecoration(
                      color: ravenBlue.withValues(alpha: 0.12),
                      borderRadius: BorderRadius.circular(10),
                    ),
                    child: Row(
                      children: [
                        const Icon(
                          Icons.analytics_outlined,
                          color: ravenCyan,
                        ),
                        const SizedBox(width: 10),
                        Expanded(
                          child: Text(
                            'Kemiripan: ${similarity.toStringAsFixed(2)}%',
                            style: const TextStyle(
                              color: ravenCyan,
                              fontWeight: FontWeight.bold,
                            ),
                          ),
                        ),
                      ],
                    ),
                  ),
                  const SizedBox(height: 18),

                  _comparisonContentCard(memoryA),

                  const SizedBox(height: 12),

                  _comparisonContentCard(memoryB),

                  const SizedBox(height: 20),

                  const Text(
                    'ISI MEMORI GABUNGAN',
                    style: TextStyle(
                      color: ravenCyan,
                      fontSize: 11,
                      fontWeight: FontWeight.bold,
                      letterSpacing: 1,
                    ),
                  ),

                  const SizedBox(height: 8),

                  TextField(
                    controller: mergedController,
                    minLines: 4,
                    maxLines: 9,
                    maxLength: 3000,
                    decoration: const InputDecoration(
                      hintText: 'Susun informasi yang ingin dipertahankan...',
                      border: OutlineInputBorder(),
                    ),
                  ),

                  const SizedBox(height: 8),

                  const Text(
                    'Penggabungan memperbarui memori A. '
                    'Memori B tetap tersimpan sampai kamu memilih menghapusnya.',
                    style: TextStyle(
                      color: ravenMuted,
                      fontSize: 11,
                      height: 1.5,
                    ),
                  ),
                ],
              ),
            ),
          ),
          actions: [
            TextButton(
              onPressed: busy
                  ? null
                  : () {
                      Navigator.pop(dialogContext);
                    },
              child: const Text('Tutup'),
            ),

            // KEEP BOTH
            OutlinedButton.icon(
              onPressed: busy
                  ? null
                  : () async {
                      Navigator.pop(dialogContext);

                      await reviewDuplicatePair(
                        memoryAId: memoryAId,
                        memoryBId: memoryBId,
                        action: 'kept',
                      );
                    },
              icon: const Icon(Icons.check_circle_outline),
              label: const Text('Pertahankan Keduanya'),
            ),

            // IGNORE
            OutlinedButton.icon(
              onPressed: busy
                  ? null
                  : () async {
                      Navigator.pop(dialogContext);

                      await reviewDuplicatePair(
                        memoryAId: memoryAId,
                        memoryBId: memoryBId,
                        action: 'ignored',
                      );
                    },
              icon: const Icon(Icons.visibility_off_outlined),
              label: const Text('Abaikan'),
            ),

            // MERGE
            FilledButton.icon(
              onPressed: busy
                  ? null
                  : () async {
                      final mergedContent =
                          mergedController.text.trim();

                      if (mergedContent.isEmpty) {
                        showMessage(
                          'Isi gabungan tidak boleh kosong.',
                          error: true,
                        );
                        return;
                      }

                      if (mergedContent.length > 3000) {
                        showMessage(
                          'Isi gabungan melebihi 3000 karakter.',
                          error: true,
                        );
                        return;
                      }

                      Navigator.pop(dialogContext);

                      await saveMergedMemory(
                        primaryMemory: memoryA,
                        secondaryMemory: memoryB,
                        mergedContent: mergedContent,
                      );
                    },
              icon: const Icon(Icons.merge_type_rounded),
              label: const Text('Gabungkan'),
            ),
          ],
        );
      },
    );

    mergedController.dispose();
  }

  Widget _comparisonContentCard(
    Map<String, dynamic> memory,
  ) {
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.all(12),
      decoration: BoxDecoration(
        color: ravenBg,
        borderRadius: BorderRadius.circular(9),
        border: Border.all(
          color: const Color(0xFF26344B),
        ),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Wrap(
            spacing: 7,
            runSpacing: 5,
            children: [
              tag(
                'ID ${memory['id']}',
                ravenCyan,
              ),
              tag(
                memory['category']?.toString().toUpperCase() ??
                    'GENERAL',
                ravenBlue,
              ),
            ],
          ),
          const SizedBox(height: 10),
          Text(
            memory['content']?.toString() ?? '',
            style: const TextStyle(
              fontSize: 12,
              height: 1.6,
            ),
          ),
          const SizedBox(height: 7),
          Text(
            'Sumber: ${memory['source'] ?? 'manual'}',
            style: const TextStyle(
              color: ravenMuted,
              fontSize: 10,
            ),
          ),
        ],
      ),
    );
  }

  // =========================================================
  // SAVE MERGED MEMORY
  // =========================================================

  Future<void> saveMergedMemory({
    required Map<String, dynamic> primaryMemory,
    required Map<String, dynamic> secondaryMemory,
    required String mergedContent,
  }) async {
    if (busy) return;

    final primaryId =
        (primaryMemory['id'] as num).toInt();

    final secondaryId =
        (secondaryMemory['id'] as num).toInt();

    final category =
        primaryMemory['category']?.toString() ?? 'general';

    final confirmed = await showDialog<bool>(
      context: context,
      builder: (dialogContext) {
        return AlertDialog(
          backgroundColor: ravenPanel,
          title: const Text('Konfirmasi Penggabungan'),
          content: Text(
            'Memori #$primaryId akan diperbarui.\n\n'
            'Memori #$secondaryId tetap tersimpan.\n\n'
            'Apakah kamu ingin melanjutkan?',
          ),
          actions: [
            TextButton(
              onPressed: () {
                Navigator.pop(dialogContext, false);
              },
              child: const Text('Batal'),
            ),
            FilledButton(
              onPressed: () {
                Navigator.pop(dialogContext, true);
              },
              child: const Text('Ya, Simpan'),
            ),
          ],
        );
      },
    );

    if (confirmed != true || !mounted) return;

    setState(() {
      busy = true;
    });

    try {
      final response = await sendRequest(
        http.put(
          Uri.parse('$baseUrl/$primaryId'),
          headers: {
            'Content-Type': 'application/json',
          },
          body: jsonEncode({
            'content': mergedContent,
            'category': category,
          }),
        ),
      );

      if (response.statusCode != 200) {
        throw Exception(
          getErrorMessage(
            response,
            fallback: 'Gagal menyimpan gabungan.',
          ),
        );
      }

      // Tandai pasangan sudah ditinjau setelah
      // pembaruan memori utama berhasil.
      final reviewResponse = await sendRequest(
        http.post(
          Uri.parse('$baseUrl/duplicates/review'),
          headers: {
            'Content-Type': 'application/json',
          },
          body: jsonEncode({
            'memory_a_id': primaryId,
            'memory_b_id': secondaryId,
            'action': 'kept',
          }),
        ),
      );

      if (reviewResponse.statusCode != 200) {
        throw Exception(
          'Memori berhasil diperbarui, tetapi status peninjauan '
          'pasangan belum berhasil disimpan: '
          '${getErrorMessage(reviewResponse)}',
        );
      }

      showMessage(
        'Gabungan berhasil disimpan. Kedua memori tetap tersimpan.',
      );

      await fetchMemories(showLoading: false);
      await scanDuplicates(showLoading: false);
    } catch (error) {
      showMessage(
        'Kesalahan penggabungan: $error',
        error: true,
      );

      await fetchMemories(showLoading: false);
    } finally {
      if (mounted) {
        setState(() {
          busy = false;
        });
      }
    }
  }

  // =========================================================
  // DELETE MEMORY FROM DUPLICATE MANAGER
  // =========================================================

  Future<void> deleteDuplicateMemory(
    Map<String, dynamic> memory,
  ) async {
    if (busy) return;

    final memoryId = (memory['id'] as num).toInt();

    final confirmed = await showDialog<bool>(
      context: context,
      builder: (dialogContext) {
        return AlertDialog(
          backgroundColor: ravenPanel,
          title: const Text('Hapus Memori Duplikat?'),
          content: Text(
            'Memori #$memoryId akan dihapus secara permanen.\n\n'
            '${memory['content']}\n\n'
            'Pastikan informasi penting sudah disimpan.',
          ),
          actions: [
            TextButton(
              onPressed: () {
                Navigator.pop(dialogContext, false);
              },
              child: const Text('Batal'),
            ),
            FilledButton(
              style: FilledButton.styleFrom(
                backgroundColor: Colors.redAccent,
              ),
              onPressed: () {
                Navigator.pop(dialogContext, true);
              },
              child: const Text('Hapus Permanen'),
            ),
          ],
        );
      },
    );

    if (confirmed != true || !mounted) return;

    setState(() {
      busy = true;
    });

    try {
      final response = await sendRequest(
        http.delete(
          Uri.parse('$baseUrl/$memoryId'),
        ),
      );

      if (response.statusCode != 200) {
        throw Exception(
          getErrorMessage(
            response,
            fallback: 'Gagal menghapus memori.',
          ),
        );
      }

      showMessage('Memori #$memoryId berhasil dihapus.');

      await fetchMemories(showLoading: false);
      await scanDuplicates(showLoading: false);
    } catch (error) {
      showMessage(
        'Kesalahan saat menghapus memori: $error',
        error: true,
      );
    } finally {
      if (mounted) {
        setState(() {
          busy = false;
        });
      }
    }
  }

  // =========================================================
  // SEARCH
  // =========================================================

  void onSearchChanged(String value) {
    searchDebounce?.cancel();

    searchDebounce = Timer(
      const Duration(milliseconds: 450),
      () {
        if (!mounted) return;

        searchQuery = value.trim();
        fetchMemories();
      },
    );
  }

  Future<void> searchMemories(String value) async {
    searchDebounce?.cancel();
    searchQuery = value.trim();
    await fetchMemories();
  }

  Future<void> clearSearch() async {
    searchDebounce?.cancel();
    searchController.clear();
    searchQuery = '';
    await fetchMemories();
  }

  // =========================================================
  // FILTER AND STATISTICS
  // =========================================================

  List<Map<String, dynamic>> get filteredMemories {
    if (selectedCategory == 'all') {
      return memories;
    }

    return memories.where((item) {
      return item['category']?.toString().toLowerCase() ==
          selectedCategory;
    }).toList();
  }

  int get automaticCount {
    return memories.where((item) {
      return item['source']?.toString() == 'auto';
    }).length;
  }

  int get manualCount {
    return memories.length - automaticCount;
  }

  // =========================================================
  // ADD MEMORY
  // =========================================================

  Future<void> addMemory() async {
    if (busy) return;

    final contentController = TextEditingController();
    String category = 'general';

    final result = await showDialog<bool>(
      context: context,
      builder: (dialogContext) {
        return StatefulBuilder(
          builder: (context, setDialogState) {
            return AlertDialog(
              backgroundColor: ravenPanel,
              title: const Text('Tambah Memori'),
              content: SizedBox(
                width: 450,
                child: Column(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    TextField(
                      controller: contentController,
                      maxLines: 4,
                      maxLength: 3000,
                      decoration: const InputDecoration(
                        hintText: 'Masukkan informasi yang ingin diingat...',
                        border: OutlineInputBorder(),
                      ),
                    ),
                    const SizedBox(height: 16),
                    DropdownButtonFormField<String>(
                      initialValue: category,
                      decoration: const InputDecoration(
                        labelText: 'Kategori',
                        border: OutlineInputBorder(),
                      ),
                      items: categories
                          .where((item) => item != 'all')
                          .map(
                            (item) => DropdownMenuItem(
                              value: item,
                              child: Text(item.toUpperCase()),
                            ),
                          )
                          .toList(),
                      onChanged: (value) {
                        if (value != null) {
                          setDialogState(() {
                            category = value;
                          });
                        }
                      },
                    ),
                  ],
                ),
              ),
              actions: [
                TextButton(
                  onPressed: () {
                    Navigator.pop(dialogContext, false);
                  },
                  child: const Text('Batal'),
                ),
                FilledButton(
                  onPressed: () {
                    if (contentController.text.trim().isNotEmpty) {
                      Navigator.pop(dialogContext, true);
                    }
                  },
                  child: const Text('Simpan Memori'),
                ),
              ],
            );
          },
        );
      },
    );

    if (result != true || !mounted) {
      contentController.dispose();
      return;
    }

    setState(() {
      busy = true;
    });

    try {
      final response = await sendRequest(
        http.post(
          Uri.parse(baseUrl),
          headers: {
            'Content-Type': 'application/json',
          },
          body: jsonEncode({
            'content': contentController.text.trim(),
            'category': category,
          }),
        ),
      );

      if (response.statusCode == 200) {
        showMessage('Memori berhasil disimpan.');

        searchController.clear();
        searchQuery = '';
        selectedCategory = 'all';

        await fetchMemories();
      } else {
        showMessage(
          getErrorMessage(
            response,
            fallback: 'Gagal menyimpan memori.',
          ),
          error: true,
        );
      }
    } catch (error) {
      showMessage(
        'Kesalahan penyimpanan: $error',
        error: true,
      );
    } finally {
      contentController.dispose();

      if (mounted) {
        setState(() {
          busy = false;
        });
      }
    }
  }

  // =========================================================
  // EDIT MEMORY
  // =========================================================

  Future<void> editMemory(
    Map<String, dynamic> item,
  ) async {
    if (busy) return;

    final memoryId = item['id'];

    if (memoryId == null) {
      showMessage('ID memori tidak ditemukan.', error: true);
      return;
    }

    final contentController = TextEditingController(
      text: item['content']?.toString() ?? '',
    );

    String category =
        item['category']?.toString() ?? 'general';

    final availableCategories = {
      ...categories.where((item) => item != 'all'),
      category,
    }.toList();

    final result = await showDialog<bool>(
      context: context,
      builder: (dialogContext) {
        return StatefulBuilder(
          builder: (context, setDialogState) {
            return AlertDialog(
              backgroundColor: ravenPanel,
              title: const Text('Edit Memori'),
              content: SizedBox(
                width: 450,
                child: Column(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    TextField(
                      controller: contentController,
                      maxLines: 5,
                      maxLength: 3000,
                      decoration: const InputDecoration(
                        labelText: 'Isi Memori',
                        border: OutlineInputBorder(),
                      ),
                    ),
                    const SizedBox(height: 16),
                    DropdownButtonFormField<String>(
                      initialValue: category,
                      decoration: const InputDecoration(
                        labelText: 'Kategori',
                        border: OutlineInputBorder(),
                      ),
                      items: availableCategories
                          .map(
                            (item) => DropdownMenuItem(
                              value: item,
                              child: Text(item.toUpperCase()),
                            ),
                          )
                          .toList(),
                      onChanged: (value) {
                        if (value != null) {
                          setDialogState(() {
                            category = value;
                          });
                        }
                      },
                    ),
                  ],
                ),
              ),
              actions: [
                TextButton(
                  onPressed: () {
                    Navigator.pop(dialogContext, false);
                  },
                  child: const Text('Batal'),
                ),
                FilledButton.icon(
                  onPressed: () {
                    if (contentController.text.trim().isNotEmpty) {
                      Navigator.pop(dialogContext, true);
                    }
                  },
                  icon: const Icon(Icons.save_outlined),
                  label: const Text('Perbarui'),
                ),
              ],
            );
          },
        );
      },
    );

    if (result != true || !mounted) {
      contentController.dispose();
      return;
    }

    setState(() {
      busy = true;
    });

    try {
      final response = await sendRequest(
        http.put(
          Uri.parse('$baseUrl/$memoryId'),
          headers: {
            'Content-Type': 'application/json',
          },
          body: jsonEncode({
            'content': contentController.text.trim(),
            'category': category,
          }),
        ),
      );

      if (response.statusCode == 200) {
        showMessage('Memori berhasil diperbarui.');
        await fetchMemories();
        await scanDuplicates(showLoading: false);
      } else {
        showMessage(
          getErrorMessage(
            response,
            fallback: 'Gagal memperbarui memori.',
          ),
          error: true,
        );
      }
    } catch (error) {
      showMessage(
        'Kesalahan pembaruan: $error',
        error: true,
      );
    } finally {
      contentController.dispose();

      if (mounted) {
        setState(() {
          busy = false;
        });
      }
    }
  }

  // =========================================================
  // DELETE MEMORY
  // =========================================================

  Future<void> deleteMemory(
    Map<String, dynamic> item,
  ) async {
    if (busy) return;

    final memoryId = item['id'];

    if (memoryId == null) {
      showMessage('ID memori tidak ditemukan.', error: true);
      return;
    }

    final confirmed = await showDialog<bool>(
      context: context,
      builder: (dialogContext) {
        return AlertDialog(
          backgroundColor: ravenPanel,
          title: const Text('Hapus Memori?'),
          content: Text(
            'Apakah kamu yakin ingin menghapus memori ini?\n\n'
            '${item['content']}',
          ),
          actions: [
            TextButton(
              onPressed: () {
                Navigator.pop(dialogContext, false);
              },
              child: const Text('Batal'),
            ),
            FilledButton(
              style: FilledButton.styleFrom(
                backgroundColor: Colors.redAccent,
              ),
              onPressed: () {
                Navigator.pop(dialogContext, true);
              },
              child: const Text('Hapus'),
            ),
          ],
        );
      },
    );

    if (confirmed != true || !mounted) return;

    setState(() {
      busy = true;
    });

    try {
      final response = await sendRequest(
        http.delete(
          Uri.parse('$baseUrl/$memoryId'),
        ),
      );

      if (response.statusCode == 200) {
        showMessage('Memori berhasil dihapus.');
        await fetchMemories();
        await scanDuplicates(showLoading: false);
      } else {
        showMessage(
          getErrorMessage(
            response,
            fallback: 'Gagal menghapus memori.',
          ),
          error: true,
        );
      }
    } catch (error) {
      showMessage(
        'Kesalahan penghapusan: $error',
        error: true,
      );
    } finally {
      if (mounted) {
        setState(() {
          busy = false;
        });
      }
    }
  }

  // =========================================================
  // BACKUP
  // =========================================================

  Future<void> createBackup() async {
    if (busy) return;

    setState(() {
      busy = true;
    });

    try {
      final response = await sendRequest(
        http.post(
          Uri.parse('$baseUrl/backup'),
        ),
        timeoutSeconds: 30,
      );

      if (response.statusCode == 200) {
        final data = decodeResponse(response);

        showMessage(
          data['message']?.toString() ??
              'Backup berhasil dibuat.',
        );
      } else {
        showMessage(
          getErrorMessage(
            response,
            fallback: 'Backup gagal.',
          ),
          error: true,
        );
      }
    } catch (error) {
      showMessage(
        'Kesalahan backup: $error',
        error: true,
      );
    } finally {
      if (mounted) {
        setState(() {
          busy = false;
        });
      }
    }
  }

  // =========================================================
  // RESTORE
  // =========================================================

  Future<void> restoreBackup() async {
    if (busy) return;

    final confirmed = await showDialog<bool>(
      context: context,
      builder: (dialogContext) {
        return AlertDialog(
          backgroundColor: ravenPanel,
          title: const Text('Pulihkan Backup Memori?'),
          content: const Text(
            'Database saat ini akan digantikan oleh backup. '
            'Salinan keamanan database saat ini akan dibuat terlebih dahulu. '
            'Memori yang dibuat setelah backup mungkin akan hilang.',
          ),
          actions: [
            TextButton(
              onPressed: () {
                Navigator.pop(dialogContext, false);
              },
              child: const Text('Batal'),
            ),
            FilledButton(
              style: FilledButton.styleFrom(
                backgroundColor: Colors.orange,
              ),
              onPressed: () {
                Navigator.pop(dialogContext, true);
              },
              child: const Text('Pulihkan'),
            ),
          ],
        );
      },
    );

    if (confirmed != true || !mounted) return;

    setState(() {
      busy = true;
    });

    try {
      final response = await sendRequest(
        http.post(
          Uri.parse('$baseUrl/restore'),
        ),
        timeoutSeconds: 30,
      );

      if (response.statusCode == 200) {
        showMessage('Backup memori berhasil dipulihkan.');

        searchController.clear();
        searchQuery = '';
        selectedCategory = 'all';

        duplicatePairs = [];

        await fetchMemories();
        await scanDuplicates(showLoading: false);
      } else {
        showMessage(
          getErrorMessage(
            response,
            fallback: 'Pemulihan backup gagal.',
          ),
          error: true,
        );
      }
    } catch (error) {
      showMessage(
        'Kesalahan pemulihan: $error',
        error: true,
      );
    } finally {
      if (mounted) {
        setState(() {
          busy = false;
        });
      }
    }
  }

  // =========================================================
  // STAT CARD
  // =========================================================

  Widget statCard(
    String title,
    String value,
    IconData icon,
  ) {
    return Container(
      padding: const EdgeInsets.all(18),
      decoration: BoxDecoration(
        color: ravenPanel,
        borderRadius: BorderRadius.circular(13),
        border: Border.all(
          color: const Color(0xFF202B40),
        ),
      ),
      child: Row(
        children: [
          Container(
            width: 43,
            height: 43,
            decoration: BoxDecoration(
              color: ravenBlue.withValues(alpha: 0.15),
              borderRadius: BorderRadius.circular(11),
            ),
            child: Icon(
              icon,
              color: ravenCyan,
            ),
          ),
          const SizedBox(width: 13),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  value,
                  style: const TextStyle(
                    fontSize: 23,
                    fontWeight: FontWeight.bold,
                  ),
                ),
                Text(
                  title,
                  style: const TextStyle(
                    color: ravenMuted,
                    fontSize: 11,
                  ),
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }

  // =========================================================
  // CATEGORY BUTTON
  // =========================================================

  Widget categoryButton(String category) {
    final active = selectedCategory == category;

    return Padding(
      padding: const EdgeInsets.only(right: 8),
      child: ChoiceChip(
        label: Text(
          category == 'all'
              ? 'Semua Memori'
              : category.toUpperCase(),
        ),
        selected: active,
        onSelected: (_) {
          setState(() {
            selectedCategory = category;
          });
        },
        selectedColor: ravenBlue.withValues(alpha: 0.25),
        backgroundColor: ravenPanel,
        labelStyle: TextStyle(
          color: active ? ravenCyan : ravenMuted,
          fontSize: 11,
        ),
        side: BorderSide(
          color: active
              ? ravenBlue
              : const Color(0xFF26344B),
        ),
      ),
    );
  }

  // =========================================================
  // MEMORY TAG
  // =========================================================

  Widget tag(
    String text,
    Color color,
  ) {
    return Container(
      padding: const EdgeInsets.symmetric(
        horizontal: 9,
        vertical: 5,
      ),
      decoration: BoxDecoration(
        color: color.withValues(alpha: 0.10),
        borderRadius: BorderRadius.circular(6),
      ),
      child: Text(
        text,
        style: TextStyle(
          color: color,
          fontSize: 9,
          fontWeight: FontWeight.bold,
          letterSpacing: 0.5,
        ),
      ),
    );
  }

  // =========================================================
  // DUPLICATE CARD
  // =========================================================

  Widget duplicateCard(
    Map<String, dynamic> pair,
  ) {
    final memoryA =
        Map<String, dynamic>.from(pair['memory_a'] as Map);

    final memoryB =
        Map<String, dynamic>.from(pair['memory_b'] as Map);

    final similarity =
        (pair['similarity_percent'] as num?)?.toDouble() ?? 0;

    final isExactDuplicate =
        memoryA['content'] == memoryB['content'];

    return Container(
      margin: const EdgeInsets.only(bottom: 12),
      padding: const EdgeInsets.all(16),
      decoration: BoxDecoration(
        color: ravenPanel,
        borderRadius: BorderRadius.circular(13),
        border: Border.all(
          color: const Color(0xFF34435B),
        ),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              const Icon(
                Icons.copy_all_rounded,
                color: ravenCyan,
                size: 20,
              ),
              const SizedBox(width: 8),
              Expanded(
                child: Text(
                  'Memori #${memoryA['id']} dan #${memoryB['id']}',
                  style: const TextStyle(
                    fontWeight: FontWeight.bold,
                    fontSize: 12,
                  ),
                ),
              ),
              tag(
                '${similarity.toStringAsFixed(2)}%',
                similarity >= 0.95
                    ? const Color(0xFF36D6A0)
                    : Colors.orangeAccent,
              ),
            ],
          ),
          const SizedBox(height: 13),
          Text(
            'Memori A: ${memoryA['content']}',
            maxLines: 3,
            overflow: TextOverflow.ellipsis,
            style: const TextStyle(
              color: ravenMuted,
              fontSize: 11,
              height: 1.5,
            ),
          ),
          const SizedBox(height: 8),
          Text(
            'Memori B: ${memoryB['content']}',
            maxLines: 3,
            overflow: TextOverflow.ellipsis,
            style: const TextStyle(
              color: ravenMuted,
              fontSize: 11,
              height: 1.5,
            ),
          ),
          const SizedBox(height: 12),
          Wrap(
            spacing: 8,
            runSpacing: 8,
            children: [
              tag(
                isExactDuplicate
                    ? 'DUPLIKAT PERSIS'
                    : 'KANDIDAT MIRIP',
                isExactDuplicate
                    ? const Color(0xFF36D6A0)
                    : Colors.orangeAccent,
              ),
              tag(
                '${memoryA['category']} / ${memoryB['category']}',
                ravenCyan,
              ),
            ],
          ),
          const SizedBox(height: 13),
          Wrap(
            alignment: WrapAlignment.end,
            spacing: 8,
            runSpacing: 8,
            children: [
              OutlinedButton.icon(
                onPressed: busy
                    ? null
                    : () => deleteDuplicateMemory(memoryA),
                icon: const Icon(
                  Icons.delete_outline,
                  color: Colors.redAccent,
                ),
                label: Text('Hapus #${memoryA['id']}'),
              ),
              OutlinedButton.icon(
                onPressed: busy
                    ? null
                    : () => deleteDuplicateMemory(memoryB),
                icon: const Icon(
                  Icons.delete_outline,
                  color: Colors.redAccent,
                ),
                label: Text('Hapus #${memoryB['id']}'),
              ),
              FilledButton.tonalIcon(
                onPressed: busy
                    ? null
                    : () => openDuplicateDetails(pair),
                icon: const Icon(Icons.compare_arrows),
                label: const Text('Bandingkan & Kelola'),
              ),
            ],
          ),
        ],
      ),
    );
  }

  // =========================================================
  // DUPLICATE MANAGER SECTION
  // =========================================================

  Widget duplicateManagerSection() {
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.all(18),
      decoration: BoxDecoration(
        color: ravenPanel,
        borderRadius: BorderRadius.circular(14),
        border: Border.all(
          color: const Color(0xFF26344B),
        ),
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
                  color: ravenBlue.withValues(alpha: 0.15),
                  borderRadius: BorderRadius.circular(10),
                ),
                child: const Icon(
                  Icons.content_copy_rounded,
                  color: ravenCyan,
                ),
              ),
              const SizedBox(width: 12),
              const Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      'Duplicate Memory Manager',
                      style: TextStyle(
                        fontWeight: FontWeight.bold,
                        fontSize: 15,
                      ),
                    ),
                    SizedBox(height: 4),
                    Text(
                      'Temukan dan kelola informasi memori yang mirip.',
                      style: TextStyle(
                        color: ravenMuted,
                        fontSize: 10,
                      ),
                    ),
                  ],
                ),
              ),
            ],
          ),
          const SizedBox(height: 18),
          const Text(
            'AMBANG KEMIRIPAN',
            style: TextStyle(
              color: ravenMuted,
              fontSize: 10,
              letterSpacing: 1,
            ),
          ),
          const SizedBox(height: 8),
          Row(
            children: [
              Expanded(
                child: Slider(
                  value: duplicateThreshold,
                  min: 0.70,
                  max: 0.99,
                  divisions: 29,
                  activeColor: ravenCyan,
                  inactiveColor:
                      ravenMuted.withValues(alpha: 0.2),
                  label:
                      '${(duplicateThreshold * 100).round()}%',
                  onChanged: scanningDuplicates || busy
                      ? null
                      : (value) {
                          setState(() {
                            duplicateThreshold = value;
                          });
                        },
                ),
              ),
              SizedBox(
                width: 55,
                child: Text(
                  '${(duplicateThreshold * 100).round()}%',
                  textAlign: TextAlign.end,
                  style: const TextStyle(
                    color: ravenCyan,
                    fontWeight: FontWeight.bold,
                  ),
                ),
              ),
            ],
          ),
          const SizedBox(height: 8),
          SizedBox(
            width: double.infinity,
            child: FilledButton.icon(
              onPressed: scanningDuplicates || busy
                  ? null
                  : () => scanDuplicates(),
              icon: scanningDuplicates
                  ? const SizedBox(
                      width: 17,
                      height: 17,
                      child: CircularProgressIndicator(
                        strokeWidth: 2,
                      ),
                    )
                  : const Icon(Icons.manage_search_rounded),
              label: Text(
                scanningDuplicates
                    ? 'Memindai Memori...'
                    : 'Pindai Memori Duplikat',
              ),
            ),
          ),
          if (duplicateMemoryCount > 0) ...[
            const SizedBox(height: 16),
            Wrap(
              spacing: 8,
              runSpacing: 8,
              children: [
                tag(
                  '$duplicateMemoryCount MEMORI DISEMAI',
                  ravenCyan,
                ),
                tag(
                  '$duplicateComparisonCount PERBANDINGAN',
                  ravenBlue,
                ),
                tag(
                  duplicateModel.toUpperCase(),
                  const Color(0xFF36D6A0),
                ),
              ],
            ),
          ],
          if (duplicatePairs.isNotEmpty) ...[
            const SizedBox(height: 17),
            Row(
              children: [
                const Text(
                  'HASIL PEMINDAIAN',
                  style: TextStyle(
                    fontSize: 11,
                    fontWeight: FontWeight.bold,
                    letterSpacing: 1,
                  ),
                ),
                const Spacer(),
                tag(
                  '${duplicatePairs.length} PASANGAN',
                  Colors.orangeAccent,
                ),
              ],
            ),
            const SizedBox(height: 12),
            ...duplicatePairs.map(duplicateCard),
          ] else if (!scanningDuplicates &&
              duplicateMemoryCount > 0) ...[
            const SizedBox(height: 14),
            const Center(
              child: Padding(
                padding: EdgeInsets.all(12),
                child: Column(
                  children: [
                    Icon(
                      Icons.verified_outlined,
                      color: Color(0xFF36D6A0),
                      size: 35,
                    ),
                    SizedBox(height: 8),
                    Text(
                      'Tidak ada kandidat duplikat.',
                      style: TextStyle(
                        color: ravenMuted,
                        fontSize: 12,
                      ),
                    ),
                  ],
                ),
              ),
            ),
          ],
          if (duplicateMemoryCount == 0 &&
              duplicatePairs.isEmpty &&
              !scanningDuplicates) ...[
            const SizedBox(height: 12),
            const Text(
              'Tekan tombol pindai untuk mencari memori yang memiliki kemiripan.',
              style: TextStyle(
                color: ravenMuted,
                fontSize: 11,
                height: 1.5,
              ),
            ),
          ],
        ],
      ),
    );
  }

  // =========================================================
  // MEMORY CARD
  // =========================================================

  Widget memoryCard(Map<String, dynamic> item) {
    final source =
        item['source']?.toString() ?? 'manual';

    final category =
        item['category']?.toString() ?? 'general';

    final updatedAt =
        item['updated_at']?.toString() ?? '';

    return Container(
      margin: const EdgeInsets.only(bottom: 12),
      padding: const EdgeInsets.all(17),
      decoration: BoxDecoration(
        color: ravenPanel,
        borderRadius: BorderRadius.circular(13),
        border: Border.all(
          color: const Color(0xFF202B40),
        ),
      ),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Container(
            width: 40,
            height: 40,
            decoration: BoxDecoration(
              color: ravenBlue.withValues(alpha: 0.13),
              borderRadius: BorderRadius.circular(10),
            ),
            child: const Icon(
              Icons.psychology_alt_rounded,
              color: ravenCyan,
            ),
          ),
          const SizedBox(width: 13),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Wrap(
                  spacing: 7,
                  runSpacing: 6,
                  children: [
                    tag(category.toUpperCase(), ravenCyan),
                    tag(
                      source == 'auto' ? 'AUTOMATIC' : 'MANUAL',
                      source == 'auto'
                          ? const Color(0xFF36D6A0)
                          : ravenBlue,
                    ),
                  ],
                ),
                const SizedBox(height: 11),
                Text(
                  item['content']?.toString() ?? '',
                  style: const TextStyle(
                    fontSize: 13,
                    height: 1.6,
                  ),
                ),
                const SizedBox(height: 9),
                Text(
                  'Memory ID: ${item['id']}',
                  style: const TextStyle(
                    color: ravenMuted,
                    fontSize: 10,
                  ),
                ),
                if (updatedAt.isNotEmpty) ...[
                  const SizedBox(height: 4),
                  Text(
                    'Diperbarui: $updatedAt',
                    style: const TextStyle(
                      color: ravenMuted,
                      fontSize: 10,
                    ),
                  ),
                ],
              ],
            ),
          ),
          const SizedBox(width: 5),
          Column(
            children: [
              IconButton(
                tooltip: 'Edit memori',
                onPressed: busy
                    ? null
                    : () => editMemory(item),
                icon: const Icon(
                  Icons.edit_outlined,
                  color: ravenCyan,
                ),
              ),
              IconButton(
                tooltip: 'Hapus memori',
                onPressed: busy
                    ? null
                    : () => deleteMemory(item),
                icon: const Icon(
                  Icons.delete_outline,
                  color: Colors.redAccent,
                ),
              ),
            ],
          ),
        ],
      ),
    );
  }

  // =========================================================
  // BUILD PAGE
  // =========================================================

  @override
  Widget build(BuildContext context) {
    final filtered = filteredMemories;

    return Container(
      color: ravenBg,
      child: SingleChildScrollView(
        padding: const EdgeInsets.all(25),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            const Text(
              'Long-Term Memory',
              style: TextStyle(
                fontSize: 27,
                fontWeight: FontWeight.bold,
              ),
            ),
            const SizedBox(height: 7),
            const Text(
              'Kelola semua informasi yang diingat RAVEN.',
              style: TextStyle(
                color: ravenMuted,
              ),
            ),
            const SizedBox(height: 23),

            // STATISTICS
            LayoutBuilder(
              builder: (context, constraints) {
                final columns =
                    constraints.maxWidth > 850 ? 3 : 1;

                return GridView.count(
                  crossAxisCount: columns,
                  shrinkWrap: true,
                  physics:
                      const NeverScrollableScrollPhysics(),
                  mainAxisSpacing: 12,
                  crossAxisSpacing: 12,
                  childAspectRatio:
                      columns == 1 ? 5 : 2.6,
                  children: [
                    statCard(
                      'Memori Dimuat',
                      memories.length.toString(),
                      Icons.psychology_rounded,
                    ),
                    statCard(
                      'Otomatis',
                      automaticCount.toString(),
                      Icons.auto_awesome,
                    ),
                    statCard(
                      'Manual',
                      manualCount.toString(),
                      Icons.edit_note_rounded,
                    ),
                  ],
                );
              },
            ),

            const SizedBox(height: 25),

            // ACTION BUTTONS
            Wrap(
              spacing: 10,
              runSpacing: 10,
              children: [
                FilledButton.icon(
                  onPressed: busy ? null : addMemory,
                  icon: const Icon(Icons.add),
                  label: const Text('Tambah Memori'),
                ),
                OutlinedButton.icon(
                  onPressed: busy ? null : createBackup,
                  icon: const Icon(Icons.backup_outlined),
                  label: const Text('Backup'),
                ),
                OutlinedButton.icon(
                  onPressed: busy ? null : restoreBackup,
                  icon: const Icon(Icons.restore),
                  label: const Text('Restore'),
                ),
                OutlinedButton.icon(
                  onPressed: busy ? null : fetchMemories,
                  icon: const Icon(Icons.refresh),
                  label: const Text('Refresh'),
                ),
              ],
            ),

            if (busy) ...[
              const SizedBox(height: 15),
              const LinearProgressIndicator(
                color: ravenCyan,
                backgroundColor: ravenPanel,
              ),
            ],

            const SizedBox(height: 25),

            // DUPLICATE MANAGER
            duplicateManagerSection(),

            const SizedBox(height: 25),

            // SEARCH
            const Text(
              'CARI MEMORI',
              style: TextStyle(
                color: ravenMuted,
                fontSize: 11,
                letterSpacing: 1.5,
              ),
            ),
            const SizedBox(height: 10),
            TextField(
              controller: searchController,
              onChanged: onSearchChanged,
              onSubmitted: searchMemories,
              decoration: InputDecoration(
                hintText: 'Cari informasi yang tersimpan...',
                prefixIcon: const Icon(
                  Icons.search,
                  color: ravenMuted,
                ),
                suffixIcon: IconButton(
                  icon: Icon(
                    searchController.text.isEmpty
                        ? Icons.search
                        : Icons.close,
                  ),
                  onPressed: searchController.text.isEmpty
                      ? () => searchMemories(
                            searchController.text,
                          )
                      : clearSearch,
                ),
                filled: true,
                fillColor: ravenPanel,
                border: OutlineInputBorder(
                  borderRadius: BorderRadius.circular(11),
                  borderSide: const BorderSide(
                    color: Color(0xFF26344B),
                  ),
                ),
                enabledBorder: OutlineInputBorder(
                  borderRadius: BorderRadius.circular(11),
                  borderSide: const BorderSide(
                    color: Color(0xFF26344B),
                  ),
                ),
              ),
            ),

            const SizedBox(height: 20),

            // CATEGORIES
            const Text(
              'KATEGORI',
              style: TextStyle(
                color: ravenMuted,
                fontSize: 11,
                letterSpacing: 1.5,
              ),
            ),
            const SizedBox(height: 9),
            SingleChildScrollView(
              scrollDirection: Axis.horizontal,
              child: Row(
                children:
                    categories.map(categoryButton).toList(),
              ),
            ),

            const SizedBox(height: 22),

            // MEMORY LIST HEADER
            Row(
              children: [
                const Text(
                  'MEMORI TERSIMPAN',
                  style: TextStyle(
                    fontSize: 12,
                    fontWeight: FontWeight.bold,
                    letterSpacing: 1.2,
                  ),
                ),
                const Spacer(),
                Text(
                  '${filtered.length} item',
                  style: const TextStyle(
                    color: ravenMuted,
                    fontSize: 11,
                  ),
                ),
              ],
            ),

            const SizedBox(height: 13),

            // MEMORY LIST
            if (loading)
              const Padding(
                padding: EdgeInsets.all(35),
                child: Center(
                  child: CircularProgressIndicator(
                    color: ravenCyan,
                  ),
                ),
              )
            else if (filtered.isEmpty)
              Container(
                width: double.infinity,
                padding: const EdgeInsets.all(35),
                decoration: BoxDecoration(
                  color: ravenPanel,
                  borderRadius: BorderRadius.circular(13),
                ),
                child: const Column(
                  children: [
                    Icon(
                      Icons.inventory_2_outlined,
                      size: 42,
                      color: ravenMuted,
                    ),
                    SizedBox(height: 12),
                    Text('Tidak ada memori ditemukan.'),
                    SizedBox(height: 5),
                    Text(
                      'RAVEN belum memiliki informasi tersimpan '
                      'dalam kategori ini.',
                      textAlign: TextAlign.center,
                      style: TextStyle(
                        color: ravenMuted,
                        fontSize: 11,
                      ),
                    ),
                  ],
                ),
              )
            else
              ...filtered.map(memoryCard),
          ],
        ),
      ),
    );
  }
}
