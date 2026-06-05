# KIRO Specification — AI Fitness Coach (Snapdragon NPU Edition)

## Project Overview

A real-time AI-powered fitness coaching Android application that runs entirely on-device using the Qualcomm Snapdragon 8 Elite (SM8750) NPU. The app detects exercise type, counts repetitions, validates form, and logs performance telemetry — all without any cloud dependency.

**Target device:** Snapdragon 8 Elite (SM8750) — Hexagon V79 NPU  
**Runtime stack:** QAIRT SDK v2.46.0 · SNPE C++ API · Android NDK r26c  
**Existing foundation:** QIDK VisionSolution4-PoseEstimation (YoloNAS + HRNet)

---

## Supported Exercises

| Exercise | Primary Joints Tracked | Key Angle | Rep Thresholds |
|---|---|---|---|
| Bicep Curl | Shoulder, Elbow, Wrist | Elbow flexion | Concentric < 45° · Eccentric > 160° |
| Squat | Hip, Knee, Ankle | Knee flexion | Concentric < 90° · Eccentric > 160° |
| Push-up | Shoulder, Elbow, Wrist | Elbow flexion | Concentric < 90° · Eccentric > 160° |
| Shoulder Press | Shoulder, Elbow, Wrist | Elbow extension | Concentric > 160° · Eccentric < 90° |
| Jumping Jacks | Shoulder, Hip, Ankle | Arm abduction + leg spread | Open > 140° · Closed < 30° |

---

## System Architecture

### Layer 1 — NPU Model Execution

**Input:** Live camera frames at 60–120 FPS fed into volatile memory.

**Models running on Hexagon V79 HTP:**

| Model | Input Size | Task | Output |
|---|---|---|---|
| YoloNAS-SSD (existing) | 320×320 | Person detection | Bounding boxes + confidence scores |
| HRNet (existing) | 256×192 | Pose estimation | 17-keypoint skeleton (COCO format) |
| ExerciseClassifier (new) | 66 floats | Exercise classification | Exercise class + confidence |

**Output per frame:**
- Active exercise class (Bicep Curl / Squat / Push-up / Shoulder Press / Jumping Jacks / Rest)
- 33-landmark coordinate array: `float[66]` of normalized `(x, y)` pairs

> Note: The existing HRNet outputs 17 COCO keypoints. The classifier will be trained on those 17 keypoints (34 floats). The 33-landmark / 66-float format is the target if you upgrade to a MediaPipe-compatible model via Qualcomm AI Hub.

---

### Layer 2 — Native C++ Engine (`inference.cpp` / `inference_helper.cpp`)

**Responsibilities:**
- Zero-copy ingestion of NPU output buffers via JNI
- Joint angle computation using vector dot-product
- Form violation detection via static boundary thresholds
- Per-exercise joint mapping

**Joint mapping per exercise:**

```cpp
// Bicep Curl
joints["bicep_curl"] = {SHOULDER, ELBOW, WRIST};

// Squat
joints["squat"] = {HIP, KNEE, ANKLE};

// Push-up
joints["pushup"] = {SHOULDER, ELBOW, WRIST};

// Shoulder Press
joints["shoulder_press"] = {SHOULDER, ELBOW, WRIST};

// Jumping Jacks
joints["jumping_jacks"] = {SHOULDER, HIP, ANKLE};
```

**Angle computation (vector dot-product):**

```cpp
float computeAngle(float ax, float ay, float bx, float by, float cx, float cy) {
    float v1x = ax - bx, v1y = ay - by;
    float v2x = cx - bx, v2y = cy - by;
    float dot = v1x*v2x + v1y*v2y;
    float mag = sqrt(v1x*v1x + v1y*v1y) * sqrt(v2x*v2x + v2y*v2y);
    return acos(dot / mag) * 180.0f / M_PI;
}
```

**Form violation flags:**

| Violation | Exercise | Condition |
|---|---|---|
| Shoulder drift | Bicep Curl | Shoulder Y moves > 15px from baseline |
| Core sway | Squat | Hip X deviation > 20px from center |
| Elbow flare | Push-up | Elbow X outside shoulder width by > 25px |
| Wrist drop | Shoulder Press | Wrist Y below shoulder Y at full extension |
| Asymmetric jump | Jumping Jacks | Left/right angle difference > 20° |

**C++ output struct returned to Kotlin via JNI:**

```cpp
struct FrameResult {
    int   exerciseClass;       // 0=Rest,1=BicepCurl,2=Squat,3=Pushup,4=ShoulderPress,5=JumpingJacks
    float jointAngle;          // Primary joint angle in degrees
    bool  formViolation;       // True if any threshold exceeded
    int   violationType;       // Enum: SHOULDER_DRIFT, CORE_SWAY, etc.
    float keypoints[66];       // Normalized (x,y) pairs for all 33 landmarks
    long  inferenceTimeNs;     // NPU inference time in nanoseconds
    long  cpuFallbackTimeNs;   // CPU reference time (computed in background for HUD)
};
```

---

### Layer 3 — Kotlin State Machine (RepCounter)

**File:** `RepCounterEngine.kt`

**States per exercise:**

```
IDLE → ECCENTRIC → CONCENTRIC → ECCENTRIC → (repeat)
```

**State transition logic:**

```kotlin
enum class Phase { IDLE, ECCENTRIC, CONCENTRIC }

class RepCounterEngine(val exercise: ExerciseType) {

    var repCount = 0
    var phase = Phase.IDLE
    val repHistory = mutableListOf<RepRecord>()

    fun processAngle(angle: Float, formViolation: Boolean, timestamp: Long) {
        val thresholds = exercise.thresholds  // loaded from ExerciseConfig

        when (phase) {
            Phase.IDLE -> {
                if (angle > thresholds.eccentricMin) phase = Phase.ECCENTRIC
            }
            Phase.ECCENTRIC -> {
                if (angle < thresholds.concentricMax) phase = Phase.CONCENTRIC
            }
            Phase.CONCENTRIC -> {
                if (angle > thresholds.eccentricMin) {
                    phase = Phase.ECCENTRIC
                    repCount++
                    repHistory.add(RepRecord(
                        repNumber   = repCount,
                        peakAngle   = angle,
                        formValid   = !formViolation,
                        timestamp   = timestamp
                    ))
                }
            }
        }
    }
}
```

**Data class for rep logging:**

```kotlin
data class RepRecord(
    val repNumber : Int,
    val peakAngle : Float,
    val formValid : Boolean,
    val timestamp : Long
)
```

---

### Layer 4 — UI Rendering & Local Database

#### 4.1 Camera + Skeleton Overlay (`CameraFragment.kt`)

- Extends existing `CameraFragment.java` logic to Kotlin
- Draws 17 keypoint circles + connecting skeleton lines on `Canvas` via Adreno GPU
- Overlays form violation highlight (joint turns red) when `formViolation == true`
- Rep counter badge updates on every confirmed rep

#### 4.2 Performance HUD (`HudView.kt`)

Side-by-side progress bars showing:

| Metric | Source |
|---|---|
| NPU inference time | `FrameResult.inferenceTimeNs` |
| CPU fallback time | `FrameResult.cpuFallbackTimeNs` |
| Speedup ratio | `cpuTime / npuTime` (e.g. "8.4×") |

HUD refreshes at 10 Hz (every 100ms) to avoid UI thread overload.

#### 4.3 Form Status Widget (`FormStatusView.kt`)

Color states:

| State | Color | Condition |
|---|---|---|
| Good | Green `#22C55E` | No violation for last 10 frames |
| Warning | Amber `#F59E0B` | Violation detected |
| Error | Red `#EF4444` | Violation persists > 30 frames |

#### 4.4 Exercise Selector (`ExerciseSelectorFragment.kt`)

- Bottom sheet with 5 exercise cards (icon + name)
- Tapping a card sets active exercise class and resets rep counter
- Auto-detection mode: reads `exerciseClass` from C++ and selects automatically

---

## Database Schema (Room / SQLite)

**File:** `AppDatabase.kt`

```kotlin
@Entity(tableName = "workout_sessions")
data class WorkoutSession(
    @PrimaryKey(autoGenerate = true) val id: Int = 0,
    val startTimestamp : Long,
    val endTimestamp   : Long,
    val exerciseType   : String,
    val totalReps      : Int,
    val validReps      : Int,
    val avgPeakAngle   : Float,
    val runtime        : String   // "NPU" | "GPU" | "CPU"
)

@Entity(tableName = "rep_records")
data class RepRecordEntity(
    @PrimaryKey(autoGenerate = true) val id: Int = 0,
    val sessionId    : Int,
    val repNumber    : Int,
    val peakAngle    : Float,
    val formValid    : Boolean,
    val timestamp    : Long
)
```

**DAOs:**

```kotlin
@Dao
interface WorkoutDao {
    @Insert suspend fun insertSession(session: WorkoutSession): Long
    @Insert suspend fun insertRep(rep: RepRecordEntity)
    @Query("SELECT * FROM workout_sessions ORDER BY startTimestamp DESC")
    fun getAllSessions(): Flow<List<WorkoutSession>>
    @Query("SELECT * FROM rep_records WHERE sessionId = :sid ORDER BY repNumber ASC")
    suspend fun getRepsForSession(sid: Int): List<RepRecordEntity>
}
```

All DB writes happen in a background coroutine (`Dispatchers.IO`) — the camera frame thread is never blocked.

---

## File Structure (changes from QIDK baseline)

```
VisionSolution4-PoseEstimation/
└── app/src/main/
    ├── assets/
    │   ├── Quant_yoloNas_s_320.dlc        ← existing
    │   ├── hrnet_axis_int8.dlc             ← existing
    │   └── exercise_classifier.dlc         ← NEW: lightweight MLP classifier
    ├── cpp/
    │   ├── inference.cpp                   ← MODIFY: add angle + form logic
    │   ├── inference_helper.cpp            ← MODIFY: add joint mapping
    │   └── posedetectionYoloNAS.cpp        ← MODIFY: expose FrameResult struct
    └── java/com/qc/posedetectionYoloNAS/
        ├── CameraFragment.java             ← MODIFY: wire to Kotlin HUD + overlay
        ├── SNPEHelper.java                 ← MODIFY: load classifier DLC
        ├── RepCounterEngine.kt             ← NEW
        ├── ExerciseConfig.kt               ← NEW: thresholds per exercise
        ├── HudView.kt                      ← NEW
        ├── FormStatusView.kt               ← NEW
        ├── ExerciseSelectorFragment.kt     ← NEW
        ├── SessionSummaryFragment.kt       ← NEW
        └── db/
            ├── AppDatabase.kt              ← NEW
            ├── WorkoutDao.kt               ← NEW
            └── RepRecordEntity.kt          ← NEW
```

---

## Build & Gradle Changes

Add to `app/build.gradle`:

```groovy
dependencies {
    // Room database
    implementation "androidx.room:room-runtime:2.6.1"
    implementation "androidx.room:room-ktx:2.6.1"
    kapt "androidx.room:room-compiler:2.6.1"

    // Kotlin coroutines
    implementation "org.jetbrains.kotlinx:kotlinx-coroutines-android:1.7.3"

    // Lifecycle + ViewModel
    implementation "androidx.lifecycle:lifecycle-viewmodel-ktx:2.7.0"
    implementation "androidx.lifecycle:lifecycle-runtime-ktx:2.7.0"
}
```

---

## Screen Flow

```
Splash / Permission Request
        ↓
Exercise Selector (bottom sheet)
        ↓
Live Camera View ──── Form Status Widget (top-right)
    │                 Rep Counter Badge (top-center)
    │                 Performance HUD (bottom overlay)
    │                 Runtime Toggle (CPU / GPU / DSP)
    ↓
Session Summary (on stop)
    │  - Total reps / valid reps
    │  - Avg peak angle per exercise
    │  - Per-rep timeline (scrollable list)
    ↓
History Screen (all sessions from Room DB)
```

---

## Key Implementation Notes for KIRO

1. **Do not modify DLC loading logic** in `SNPEHelper.java` — only add a third `build_network_classifier` call following the same pattern as `build_network_BB` and `build_network_pose`.

2. **Zero-copy buffer path** is already set up in `inference.cpp` via `useUserSuppliedBuffers(true)`. The new angle computation reads from the same `applicationOutputBuffers` — no extra allocation needed.

3. **JNI method naming** must follow the existing convention: `Java_com_qc_posedetectionYoloNAS_<ClassName>_<methodName>`.

4. **setenforce 0 resets on reboot** — remind the user to re-run `adb root && adb shell setenforce 0` after every device reboot to keep HTP runtime active.

5. **Room database must not run on the main thread** — all DAO calls use `suspend` functions dispatched on `Dispatchers.IO` via a `viewModelScope.launch` block.

6. **ExerciseConfig.kt** should be a singleton object with a `map` of `ExerciseType → Thresholds` so the C++ layer and Kotlin state machine share the same values (pass thresholds down via JNI on exercise change).

---

## Exercise Classifier (new DLC)

**Architecture:** Lightweight 3-layer MLP  
**Input:** 34 floats (17 keypoint x,y pairs, normalized 0–1)  
**Output:** Softmax over 6 classes (Rest, BicepCurl, Squat, Pushup, ShoulderPress, JumpingJacks)  
**Target inference time on V79 NPU:** < 0.5ms

**Training path (inside Docker):**
1. Collect labeled pose sequences using the existing HRNet output
2. Export to ONNX: `torch.onnx.export(classifier, dummy_input, "classifier.onnx")`
3. Convert: `snpe-onnx-to-dlc -i classifier.onnx -o exercise_classifier.dlc`
4. Quantize: `snpe-dlc-quantize --input_dlc exercise_classifier.dlc --output_dlc exercise_classifier_int8.dlc --input_list calib_list.txt`
5. Copy to `app/src/main/assets/`

---

## References

- QIDK Repository: https://github.com/quic/qidk
- QAIRT SDK Docs: https://docs.qualcomm.com/bundle/publicresource/topics/80-63442-2/setup.html
- Qualcomm AI Hub: https://aihub.qualcomm.com
- HRNet Keypoint Format: https://github.com/HRNet/HRNet-Human-Pose-Estimation
- Room Database: https://developer.android.com/training/data-storage/room
