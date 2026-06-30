import 'dart:io';

import 'package:flutter_image_compress/flutter_image_compress.dart';
import 'package:path/path.dart' as p;
import 'package:path_provider/path_provider.dart';

class ImageCompressor {
  static Future<File?> compressToWebp(
    File file, {
    int quality = 70,
    int minWidth = 1280,
    int minHeight = 1280,
  }) async {
    final tempDir = await getTemporaryDirectory();

    final targetPath = p.join(
      tempDir.path,
      "${DateTime.now().millisecondsSinceEpoch}.webp",
    );

    final result = await FlutterImageCompress.compressAndGetFile(
      file.absolute.path,
      targetPath,
      format: CompressFormat.webp,
      quality: quality,
      minWidth: minWidth,
      minHeight: minHeight,
    );

    if (result == null) return null;
    return File(result.path);
  }
}
