import 'dart:io';
import 'dart:math';
import 'dart:ui';

import 'package:google_mlkit_face_detection/google_mlkit_face_detection.dart';
import 'package:image/image.dart' as img;

class DetectedFaceCrop {
  DetectedFaceCrop({required this.filePath, required this.face});

  final String filePath;
  final Face face;

  File get file => File(filePath);
  Rect get boundingBox => face.boundingBox;
  double? get rotX => face.headEulerAngleX;
  double? get rotY => face.headEulerAngleY;
  double? get rotZ => face.headEulerAngleZ;
  double? get smilingProbability => face.smilingProbability;
  int? get trackingId => face.trackingId;

  Point<int>? landmark(FaceLandmarkType type) => face.landmarks[type]?.position;
}

class FaceComparisonResult {
  FaceComparisonResult({
    required this.similarity,
    required this.cosineSimilarity,
    required this.appearanceSimilarity,
    required this.geometrySimilarity,
    required this.colorSimilarity,
    required this.textureSimilarity,
    required this.qualityScore,
    required this.face1CropPath,
    required this.face2CropPath,
    required this.face1Embedding,
    required this.face2Embedding,
    required this.face1,
    required this.face2,
  });

  final double similarity;
  final double cosineSimilarity;
  final double appearanceSimilarity;
  final double geometrySimilarity;
  final double colorSimilarity;
  final double textureSimilarity;
  final double qualityScore;
  final String face1CropPath;
  final String face2CropPath;
  final List<double> face1Embedding;
  final List<double> face2Embedding;
  final Face face1;
  final Face face2;

  bool isMatch({double threshold = 0.80}) => similarity >= threshold;
}

class MlkitService {
  MlkitService._();
  static final MlkitService instance = MlkitService._();

  final FaceDetector _faceDetector = FaceDetector(
    options: FaceDetectorOptions(
      performanceMode: FaceDetectorMode.accurate,
      enableContours: true,
      enableLandmarks: true,
      enableClassification: true,
      enableTracking: true,
    ),
  );

  bool _isClosed = false;

  Future<List<Face>> detectFaces(InputImage inputImage) async {
    if (_isClosed) {
      throw StateError(
        'FaceDetector is closed. Recreate MlkitService instance.',
      );
    }

    return _faceDetector.processImage(inputImage);
  }

  Future<List<Face>> detectFacesFromFilePath(String filePath) async {
    final inputImage = InputImage.fromFilePath(filePath);
    return detectFaces(inputImage);
  }

  Future<List<DetectedFaceCrop>> detectAndCropFacesFromFilePath(
    String filePath, {
    String? outputDirectoryPath,
  }) async {
    final inputImage = InputImage.fromFilePath(filePath);
    final faces = await detectFaces(inputImage);
    if (faces.isEmpty) return [];
    final sourceFile = File(filePath);
    if (!sourceFile.existsSync()) return [];
    final bytes = await sourceFile.readAsBytes();
    final sourceImage = img.decodeImage(bytes);
    if (sourceImage == null) return [];
    final outputDirectory = outputDirectoryPath == null
        ? await Directory.systemTemp.createTemp('mlkit_faces_')
        : Directory(outputDirectoryPath);
    if (!await outputDirectory.exists()) {
      await outputDirectory.create(recursive: true);
    }
    final now = DateTime.now().millisecondsSinceEpoch;
    final results = <DetectedFaceCrop>[];

    for (var index = 0; index < faces.length; index++) {
      final face = faces[index];
      final imgW = sourceImage.width.toDouble();
      final imgH = sourceImage.height.toDouble();
      final box = face.boundingBox;

      // --- Batas horizontal: gunakan landmark telinga ---
      final leftEarPt = face.landmarks[FaceLandmarkType.leftEar]?.position;
      final rightEarPt = face.landmarks[FaceLandmarkType.rightEar]?.position;

      double cropLeft, cropRight;
      if (leftEarPt != null && rightEarPt != null) {
        final earL = min(leftEarPt.x.toDouble(), rightEarPt.x.toDouble());
        final earR = max(leftEarPt.x.toDouble(), rightEarPt.x.toDouble());
        // Padding 4% dari lebar antar-telinga — headset di luar tidak masuk
        final pad = (earR - earL) * 0.04;
        cropLeft = (earL - pad).clamp(0.0, imgW);
        cropRight = (earR + pad).clamp(0.0, imgW);
      } else {
        // Fallback: potong 8% tepi kiri-kanan bounding box
        cropLeft = (box.left + box.width * 0.08).clamp(0.0, imgW);
        cropRight = (box.right - box.width * 0.08).clamp(0.0, imgW);
      }

      // --- Batas vertikal: dari dahi sampai dagu berbasis mata & mulut ---
      final leftEyePt = face.landmarks[FaceLandmarkType.leftEye]?.position;
      final rightEyePt = face.landmarks[FaceLandmarkType.rightEye]?.position;
      final bottomMouthPt =
          face.landmarks[FaceLandmarkType.bottomMouth]?.position;

      final double eyeY = (leftEyePt != null && rightEyePt != null)
          ? (leftEyePt.y.toDouble() + rightEyePt.y.toDouble()) / 2.0
          : box.top + box.height * 0.30;

      final double mouthY = bottomMouthPt != null
          ? bottomMouthPt.y.toDouble()
          : box.bottom - box.height * 0.12;

      final double faceH = mouthY - eyeY;
      // Atas: naik 90% dari jarak mata ke atas (menutupi dahi + sedikit rambut)
      // Bawah: turun 38% dari jarak mata–mulut (menutupi dagu)
      final double cropTop = (eyeY - faceH * 0.90).clamp(0.0, imgH);
      final double cropBottom = (mouthY + faceH * 0.38).clamp(0.0, imgH);

      final int left = cropLeft.floor();
      final int top = cropTop.floor();
      final int width = (cropRight - cropLeft).ceil();
      final int height = (cropBottom - cropTop).ceil();

      if (width < 48 || height < 48) continue;

      // Validasi rasio aspek: wajah manusia ~0.55–1.05 (lebar/tinggi)
      final double ratio = width / height;
      if (ratio < 0.50 || ratio > 1.10) continue;

      final cropped = img.copyCrop(
        sourceImage,
        x: left,
        y: top,
        width: width,
        height: height,
      );

      final outputPath =
          '${outputDirectory.path}${Platform.pathSeparator}face_${now}_$index.jpg';
      await File(outputPath).writeAsBytes(img.encodeJpg(cropped, quality: 95));
      results.add(DetectedFaceCrop(filePath: outputPath, face: face));
    }
    return results;
  }

  Future<void> dispose() async {
    if (_isClosed) return;
    _isClosed = true;
    await _faceDetector.close();
  }

  Future<FaceComparisonResult> compareFacesFromPaths({
    required String face1Path,
    required String face2Path,
    String? outputDirectoryPath,
  }) async {
    final face1Crops = await detectAndCropFacesFromFilePath(
      face1Path,
      outputDirectoryPath: outputDirectoryPath,
    );
    final face2Crops = await detectAndCropFacesFromFilePath(
      face2Path,
      outputDirectoryPath: outputDirectoryPath,
    );

    if (face1Crops.isEmpty || face2Crops.isEmpty) {
      throw StateError(
        'Face not detected on one or both images. '
        'face1=${face1Crops.length}, face2=${face2Crops.length}',
      );
    }

    final face1Primary = _pickLargestFace(face1Crops);
    final face2Primary = _pickLargestFace(face2Crops);

    final feature1 = await _extractFeatureBundle(face1Primary);
    final feature2 = await _extractFeatureBundle(face2Primary);

    final embedding1 = feature1.embedding;
    final embedding2 = feature2.embedding;

    if (embedding1.isEmpty || embedding2.isEmpty) {
      throw StateError('Failed to generate face embeddings.');
    }

    final appearanceSimilarity = _cosineToUnit(
      _cosineSimilarity(embedding1, embedding2),
    );
    final geometrySimilarity = _geometrySimilarity(
      face1Primary.face,
      face2Primary.face,
    );
    final colorSimilarity = _cosineToUnit(
      _cosineSimilarity(feature1.colorHistogram, feature2.colorHistogram),
    );
    final textureSimilarity = _cosineToUnit(
      _cosineSimilarity(feature1.textureHistogram, feature2.textureHistogram),
    );

    final qualityScore = min(feature1.qualityScore, feature2.qualityScore);
    var similarity =
        (0.82 * appearanceSimilarity) +
        (0.06 * geometrySimilarity) + // dikurangi
        (0.05 * qualityScore) +
        (0.025 * colorSimilarity) +
        (0.025 * textureSimilarity) +
        (0.02 * textureSimilarity);

    if (qualityScore < 0.45) {
      // SEBELUM: similarity *= pow(qualityScore, 0.5);  ← terlalu keras
      // SESUDAH: penalti proporsional, max 20% pengurangan
      final penalty = 0.80 + (0.20 * (qualityScore / 0.45));
      similarity *= penalty;
    }

    final rotYDelta =
        ((face1Primary.face.headEulerAngleY ?? 0.0) -
                (face2Primary.face.headEulerAngleY ?? 0.0))
            .abs();
    final rotZDelta =
        ((face1Primary.face.headEulerAngleZ ?? 0.0) -
                (face2Primary.face.headEulerAngleZ ?? 0.0))
            .abs();
    if (rotYDelta > 30 || rotZDelta > 25) {
      // dari 18 → 30/25
      similarity *= 0.95; // dari 0.93 → 0.95 (lebih lembut)
    }

    if (appearanceSimilarity > 0.88 && geometrySimilarity < 0.45) {
      // Jangan hard-cap, cukup kurangi sedikit
      similarity *= 0.97; // dari min(similarity, 0.82) → *0.97
    }

    similarity = similarity.clamp(0.0, 1.0);
    final cosine = (similarity * 2.0) - 1.0;

    return FaceComparisonResult(
      similarity: similarity,
      cosineSimilarity: cosine,
      appearanceSimilarity: appearanceSimilarity,
      geometrySimilarity: geometrySimilarity,
      colorSimilarity: colorSimilarity,
      textureSimilarity: textureSimilarity,
      qualityScore: qualityScore,
      face1CropPath: face1Primary.filePath,
      face2CropPath: face2Primary.filePath,
      face1Embedding: embedding1,
      face2Embedding: embedding2,
      face1: face1Primary.face,
      face2: face2Primary.face,
    );
  }

  DetectedFaceCrop _pickLargestFace(List<DetectedFaceCrop> faces) {
    return faces.reduce((current, next) {
      final currentArea =
          current.boundingBox.width.abs() * current.boundingBox.height.abs();
      final nextArea =
          next.boundingBox.width.abs() * next.boundingBox.height.abs();
      return nextArea > currentArea ? next : current;
    });
  }

  Future<List<double>> _extractFaceEmbedding(String croppedFacePath) async {
    final file = File(croppedFacePath);
    if (!file.existsSync()) return [];

    final bytes = await file.readAsBytes();
    final image = img.decodeImage(bytes);
    if (image == null) return [];

    final resized = img.copyResize(
      image,
      width: 56,
      height: 56,
      interpolation: img.Interpolation.average,
    );

    final values = <double>[];
    for (var y = 0; y < resized.height; y++) {
      for (var x = 0; x < resized.width; x++) {
        final pixel = resized.getPixel(x, y);
        final gray =
            ((0.299 * pixel.r) + (0.587 * pixel.g) + (0.114 * pixel.b)) / 255.0;
        values.add(gray);
      }
    }

    if (values.isEmpty) return [];

    var mean = 0.0;
    for (final v in values) {
      mean += v;
    }
    mean /= values.length;

    var variance = 0.0;
    for (final v in values) {
      final d = v - mean;
      variance += d * d;
    }
    final std = sqrt(variance / values.length);
    final safeStd = std < 1e-6 ? 1.0 : std;

    final embedding = values
        .map((v) => (v - mean) / safeStd)
        .toList(growable: false);
    return _l2Normalize(embedding);
  }

  Future<_FaceFeatureBundle> _extractFeatureBundle(
    DetectedFaceCrop crop,
  ) async {
    final embedding = await _extractFaceEmbedding(crop.filePath);
    final colorHistogram = await _extractColorHistogram(
      crop.filePath,
      binsPerChannel: 16,
    );
    final textureHistogram = await _extractTextureHistogram(
      crop.filePath,
      bins: 24,
    );
    final qualityScore = await _estimateQualityScore(crop.filePath, crop.face);

    return _FaceFeatureBundle(
      embedding: embedding,
      colorHistogram: colorHistogram,
      textureHistogram: textureHistogram,
      qualityScore: qualityScore,
    );
  }

  Future<List<double>> _extractColorHistogram(
    String imagePath, {
    int binsPerChannel = 16,
  }) async {
    final file = File(imagePath);
    if (!file.existsSync()) return [];

    final bytes = await file.readAsBytes();
    final image = img.decodeImage(bytes);
    if (image == null) return [];

    final hist = List<double>.filled(binsPerChannel * 3, 0);
    final step = 256 / binsPerChannel;
    final total = image.width * image.height;
    if (total == 0) return hist;

    for (var y = 0; y < image.height; y++) {
      for (var x = 0; x < image.width; x++) {
        final p = image.getPixel(x, y);
        final rBin = min(binsPerChannel - 1, (p.r / step).floor());
        final gBin = min(binsPerChannel - 1, (p.g / step).floor());
        final bBin = min(binsPerChannel - 1, (p.b / step).floor());

        hist[rBin] += 1;
        hist[binsPerChannel + gBin] += 1;
        hist[(binsPerChannel * 2) + bBin] += 1;
      }
    }

    for (var i = 0; i < hist.length; i++) {
      hist[i] = hist[i] / total;
    }
    return _l2Normalize(hist);
  }

  Future<List<double>> _extractTextureHistogram(
    String imagePath, {
    int bins = 24,
  }) async {
    final file = File(imagePath);
    if (!file.existsSync()) return [];

    final bytes = await file.readAsBytes();
    final image = img.decodeImage(bytes);
    if (image == null) return [];

    final resized = img.copyResize(
      image,
      width: 64,
      height: 64,
      interpolation: img.Interpolation.average,
    );

    final hist = List<double>.filled(bins, 0);
    var count = 0;

    for (var y = 0; y < resized.height - 1; y++) {
      for (var x = 0; x < resized.width - 1; x++) {
        final c = resized.getPixel(x, y);
        final r = resized.getPixel(x + 1, y);
        final d = resized.getPixel(x, y + 1);

        final cGray = (0.299 * c.r) + (0.587 * c.g) + (0.114 * c.b);
        final rGray = (0.299 * r.r) + (0.587 * r.g) + (0.114 * r.b);
        final dGray = (0.299 * d.r) + (0.587 * d.g) + (0.114 * d.b);

        final gx = (rGray - cGray).abs();
        final gy = (dGray - cGray).abs();
        final g = min(255.0, gx + gy);

        final bin = min(bins - 1, ((g / 255.0) * bins).floor());
        hist[bin] += 1;
        count++;
      }
    }

    if (count == 0) return hist;
    for (var i = 0; i < hist.length; i++) {
      hist[i] = hist[i] / count;
    }
    return _l2Normalize(hist);
  }

  Future<double> _estimateQualityScore(String imagePath, Face face) async {
    final file = File(imagePath);
    if (!file.existsSync()) return 0.0;

    final bytes = await file.readAsBytes();
    final image = img.decodeImage(bytes);
    if (image == null) return 0.0;

    final w = image.width.toDouble();
    final h = image.height.toDouble();
    final sizeScore = ((min(w, h) - 48.0) / (180.0 - 48.0)).clamp(0.0, 1.0);

    final ry = (face.headEulerAngleY ?? 0.0).abs();
    final rz = (face.headEulerAngleZ ?? 0.0).abs();
    final poseScore = (1.0 - ((ry + rz) / 60.0)).clamp(0.0, 1.0);

    final sharpness = await _estimateSharpness(imagePath);
    final sharpnessScore = (sharpness / 40.0).clamp(0.0, 1.0);

    return (0.35 * sizeScore) + (0.35 * poseScore) + (0.30 * sharpnessScore);
  }

  Future<double> _estimateSharpness(String imagePath) async {
    final file = File(imagePath);
    if (!file.existsSync()) return 0.0;

    final bytes = await file.readAsBytes();
    final image = img.decodeImage(bytes);
    if (image == null) return 0.0;

    final resized = img.copyResize(
      image,
      width: 64,
      height: 64,
      interpolation: img.Interpolation.average,
    );

    final values = <double>[];
    for (var y = 0; y < resized.height - 1; y++) {
      for (var x = 0; x < resized.width - 1; x++) {
        final c = resized.getPixel(x, y);
        final r = resized.getPixel(x + 1, y);
        final d = resized.getPixel(x, y + 1);

        final cGray = (0.299 * c.r) + (0.587 * c.g) + (0.114 * c.b);
        final rGray = (0.299 * r.r) + (0.587 * r.g) + (0.114 * r.b);
        final dGray = (0.299 * d.r) + (0.587 * d.g) + (0.114 * d.b);
        values.add((rGray - cGray).abs() + (dGray - cGray).abs());
      }
    }

    if (values.isEmpty) return 0.0;
    var mean = 0.0;
    for (final v in values) {
      mean += v;
    }
    mean /= values.length;

    var variance = 0.0;
    for (final v in values) {
      final d = v - mean;
      variance += d * d;
    }
    return sqrt(variance / values.length);
  }

  double _geometrySimilarity(Face a, Face b) {
    final sigA = _faceGeometrySignature(a);
    final sigB = _faceGeometrySignature(b);
    if (sigA.isEmpty || sigB.isEmpty) return 0.35;

    final dim = min(sigA.length, sigB.length);
    var valid = 0;
    var mae = 0.0;

    for (var i = 0; i < dim; i++) {
      final av = sigA[i];
      final bv = sigB[i];
      if (av < 0 || bv < 0) continue;
      mae += (av - bv).abs();
      valid++;
    }

    if (valid == 0) return 0.35;
    mae /= valid;
    return (1.0 - (mae / 0.30)).clamp(0.0, 1.0);
  }

  List<double> _faceGeometrySignature(Face face) {
    final box = face.boundingBox;
    final w = box.width.abs();
    final h = box.height.abs();
    if (w <= 1 || h <= 1) return [];

    final points = <FaceLandmarkType>[
      FaceLandmarkType.leftEye,
      FaceLandmarkType.rightEye,
      FaceLandmarkType.noseBase,
      FaceLandmarkType.leftMouth,
      FaceLandmarkType.rightMouth,
      FaceLandmarkType.leftEar,
      FaceLandmarkType.rightEar,
    ];

    final signature = <double>[];
    for (final type in points) {
      final p = face.landmarks[type]?.position;
      if (p == null) {
        signature.add(-1);
        signature.add(-1);
        continue;
      }

      final nx = ((p.x - box.left) / w).clamp(0.0, 1.0);
      final ny = ((p.y - box.top) / h).clamp(0.0, 1.0);
      signature.add(nx);
      signature.add(ny);
    }

    return signature;
  }

  double _cosineToUnit(double cosine) => ((cosine + 1.0) / 2.0).clamp(0.0, 1.0);

  List<double> _l2Normalize(List<double> vector) {
    if (vector.isEmpty) return vector;
    var sumSquares = 0.0;
    for (final value in vector) {
      sumSquares += value * value;
    }
    final norm = sqrt(sumSquares);
    if (norm == 0.0) return vector;
    return vector.map((value) => value / norm).toList(growable: false);
  }

  double _cosineSimilarity(List<double> a, List<double> b) {
    if (a.isEmpty || b.isEmpty) return 0.0;
    final dim = min(a.length, b.length);
    var dot = 0.0;
    var normA = 0.0;
    var normB = 0.0;

    for (var i = 0; i < dim; i++) {
      final av = a[i];
      final bv = b[i];
      dot += av * bv;
      normA += av * av;
      normB += bv * bv;
    }

    if (normA == 0.0 || normB == 0.0) return 0.0;
    return dot / (sqrt(normA) * sqrt(normB));
  }
}

class _FaceFeatureBundle {
  _FaceFeatureBundle({
    required this.embedding,
    required this.colorHistogram,
    required this.textureHistogram,
    required this.qualityScore,
  });

  final List<double> embedding;
  final List<double> colorHistogram;
  final List<double> textureHistogram;
  final double qualityScore;
}
