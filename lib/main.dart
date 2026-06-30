import 'package:facerecognition/container_injection.dart';
import 'package:facerecognition/feature/face_recognition.dart';
import 'package:flutter/material.dart';
import 'package:overlay_support/overlay_support.dart';

void main() async {
  WidgetsFlutterBinding.ensureInitialized();
  await setupInjection();
  runApp(MyApp());
}

class MyApp extends StatelessWidget {
  const MyApp({super.key});

  @override
  Widget build(BuildContext context) {
    return OverlaySupport.global(
      child: MaterialApp(
        title: "face recognition",
        home: FaceRecognitionPage(),
      ),
    );
  }
}
