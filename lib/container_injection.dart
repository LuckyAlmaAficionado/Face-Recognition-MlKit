import 'package:get_it/get_it.dart';

import 'package:facerecognition/service/camera_service.dart';
import 'package:facerecognition/service/mlkit_service.dart';

final sl = GetIt.instance;

Future<void> setupInjection() async {
  sl.registerLazySingleton<CameraService>(() => CameraService.instance);
  sl.registerLazySingleton<MlkitService>(() => MlkitService.instance);
}
