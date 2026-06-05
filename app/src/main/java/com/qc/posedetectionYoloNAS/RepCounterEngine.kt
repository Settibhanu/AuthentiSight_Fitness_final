// ============================================================================
// Copyright (c) 2024 Qualcomm Innovation Center, Inc. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// ============================================================================

package com.qc.posedetectionYoloNAS

/**
 * RepRecord — immutable data captured for each completed rep.
 */
data class RepRecord(
    val repNumber  : Int,
    val peakAngle  : Float,
    val formValid  : Boolean,
    val timestamp  : Long
)

/**
 * Phase of the rep state machine.
 */
enum class Phase { IDLE, ECCENTRIC, CONCENTRIC }

/**
 * RepCounterEngine — Kotlin state machine that counts exercise reps.
 *
 * State transitions:
 *   IDLE → ECCENTRIC    when angle > eccentricMin
 *   ECCENTRIC → CONCENTRIC   when angle < concentricMax
 *   CONCENTRIC → ECCENTRIC   when angle > eccentricMin  ← rep is counted here
 *
 * @param exercise  The active [ExerciseType]; swap via [reset] when exercise changes.
 */
class RepCounterEngine(var exercise: ExerciseType) {

    var repCount: Int = 0
        private set

    var phase: Phase = Phase.IDLE
        private set

    /** Full history of reps recorded in this session. */
    val repHistory: MutableList<RepRecord> = mutableListOf()

    /** Peak (most extreme) angle seen during the current concentric phase. */
    private var currentPeakAngle: Float = 0f

    /** True if any form violation was detected during the current rep. */
    private var currentRepHadViolation: Boolean = false

    /**
     * Feed one frame's angle + form data into the state machine.
     * Should be called from the camera processing thread — not the UI thread.
     */
    fun processAngle(angle: Float, formViolation: Boolean, timestamp: Long) {
        val thresholds = ExerciseConfig.thresholds[exercise]
            ?: return // guard against missing config

        // Track whether any violation occurred during this rep
        if (formViolation) currentRepHadViolation = true

        when (phase) {
            Phase.IDLE -> {
                if (angle > thresholds.eccentricMin) {
                    phase = Phase.ECCENTRIC
                    currentPeakAngle = angle
                    currentRepHadViolation = formViolation
                }
            }

            Phase.ECCENTRIC -> {
                if (angle < thresholds.concentricMax) {
                    phase = Phase.CONCENTRIC
                    currentPeakAngle = angle
                }
            }

            Phase.CONCENTRIC -> {
                // Track the most extreme (min) angle during concentric phase
                if (angle < currentPeakAngle) currentPeakAngle = angle

                if (angle > thresholds.eccentricMin) {
                    // Rep complete
                    phase = Phase.ECCENTRIC
                    repCount++
                    repHistory.add(
                        RepRecord(
                            repNumber = repCount,
                            peakAngle = currentPeakAngle,
                            formValid = !currentRepHadViolation,
                            timestamp = timestamp
                        )
                    )
                    // Reset per-rep trackers
                    currentPeakAngle         = angle
                    currentRepHadViolation   = formViolation
                }
            }
        }
    }

    /**
     * Reset counters and state — call when exercise type changes or a new session starts.
     */
    fun reset(newExercise: ExerciseType = exercise) {
        exercise               = newExercise
        repCount               = 0
        phase                  = Phase.IDLE
        currentPeakAngle       = 0f
        currentRepHadViolation = false
        repHistory.clear()
    }
}
