import 'dart:io';

import 'package:camera/camera.dart';
import 'package:facerecognition/container_injection.dart';
import 'package:facerecognition/service/camera_service.dart';
import 'package:facerecognition/service/image_compressor.dart';
import 'package:facerecognition/service/mlkit_service.dart';
import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';

class FaceRecognitionPage extends StatefulWidget {
  const FaceRecognitionPage({super.key});

  @override
  State<FaceRecognitionPage> createState() => _FaceRecognitionPageState();
}

class _FaceRecognitionPageState extends State<FaceRecognitionPage> {
  late CameraController controller;
  List<DetectedFaceCrop> faces = [];
  final camService = sl<CameraService>();
  final mlkitService = sl<MlkitService>();

  XFile? face1;
  XFile? face2;

  ValueNotifier<bool> isMatch = ValueNotifier(false);
  ValueNotifier<bool> isLoading = ValueNotifier(false);

  ImagePicker picker = ImagePicker();

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addPostFrameCallback((timeStamp) async {
      await initCamera();
    });
  }

  Future<void> initCamera() async {
    await camService.initCamera();

    if (camService.isCameraReady) {
      setState(() {
        controller = camService.controller;
      });
    }
  }

  @override
  void dispose() {
    camService.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(),
      body: Column(
        children: [
          Row(
            mainAxisAlignment: MainAxisAlignment.center,
            children: [
              GestureDetector(
                onTap: () async {
                  face1 = await picker.pickImage(source: ImageSource.gallery);
                  setState(() {});
                },
                child: Container(
                  height: 100,
                  width: 100,
                  color: Colors.blue,
                  child: (face1 != null)
                      ? Image.file(File(face1!.path))
                      : Icon(Icons.camera),
                ),
              ),
              GestureDetector(
                onTap: () async {
                  face2 = await picker.pickImage(source: ImageSource.gallery);
                  setState(() {});
                },
                child: Container(
                  height: 100,
                  width: 100,
                  color: Colors.blue,
                  child: (face2 != null)
                      ? Image.file(File(face2!.path))
                      : Icon(Icons.camera),
                ),
              ),
            ],
          ),
          ValueListenableBuilder(
            valueListenable: isLoading,
            builder: (context, value, child) {
              return ElevatedButton(
                onPressed: value
                    ? null
                    : () async {
                        isLoading.value = true;

                        if (face1 != null && face2 != null) {
                          // compress image
                          final face_1 = await ImageCompressor.compressToWebp(
                            File(face1!.path),
                          );
                          final face_2 = await ImageCompressor.compressToWebp(
                            File(face2!.path),
                          );

                          if (face_1 == null && face_2 == null) {
                            isMatch.value = false;
                            isLoading.value = false;
                          }

                          FaceComparisonResult results = await mlkitService
                              .compareFacesFromPaths(
                                face1Path: face_1!.path,
                                face2Path: face_2!.path,
                              );

                          face1 = XFile(results.face1CropPath);
                          face2 = XFile(results.face2CropPath);

                          final match = results.isMatch(threshold: 0.80);
                          debugPrint('log => $match');
                          isMatch.value = match;
                          isLoading.value = false;
                          setState(() {});
                        }
                      },
                child: Text('bandingkan'),
              );
            },
          ),
          ValueListenableBuilder(
            valueListenable: isMatch,
            builder: (context, value, child) {
              if (value) {
                return Text('Wajah Sama');
              } else {
                return Text('Wajah Tidak Sama');
              }
            },
          ),
        ],
      ),
      // body: Stack(
      //   children: [
      //     (camService.isCameraReady)
      //         ? CameraPreview(controller)
      //         : Text('kosong'),
      //     Positioned(
      //       child: ListView(
      //         children: faces.map((e) {
      //           return Image.file(e.file);
      //         }).toList(),
      //       ),
      //     ),
      //     Positioned(
      //       bottom: 100,
      //       child: GestureDetector(
      //         onTap: () async {
      //           XFile file = await controller.takePicture();
      //           faces = await mlkitService.detectAndCropFacesFromFilePath(
      //             file.path,
      //           );
      //         },
      //         child: Container(
      //           decoration: BoxDecoration(
      //             shape: BoxShape.circle,
      //             color: Colors.white,
      //           ),
      //           padding: const EdgeInsets.all(20),
      //           child: Icon(Icons.camera),
      //         ),
      //       ),
      //     ),
      //   ],
      // ),
    );
  }
}
