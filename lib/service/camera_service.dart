import 'package:camera/camera.dart';
import 'package:flutter/material.dart';

class CameraService {
  CameraService._();
  static final CameraService instance = CameraService._();

  // camera controller
  late CameraController _cameraController;
  late List<CameraDescription> _cameras;

  CameraController get controller => _cameraController;

  // check is camera ready
  bool _isCameraReady = false;
  bool get isCameraReady => _isCameraReady;

  Future<void> initCamera() async {
    try {
      // check if camera exists
      _cameras = await availableCameras();
      if (_cameras.isEmpty) return;

      // set camera controller
      _cameraController = CameraController(
        _cameras[1],
        enableAudio: false,
        ResolutionPreset.veryHigh,
      );

      await _cameraController.initialize();

      _isCameraReady = true;
      debugPrint('logger => camera is ready');
    } catch (e) {
      _isCameraReady = false;
    }
  }

  Future<void> dispose() async {
    _cameraController.dispose();
  }
}
