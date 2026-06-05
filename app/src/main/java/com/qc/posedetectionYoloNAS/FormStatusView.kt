// ============================================================================
// Copyright (c) 2024 Qualcomm Innovation Center, Inc. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// ============================================================================

package com.qc.posedetectionYoloNAS

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.graphics.Typeface
import android.util.AttributeSet
import android.view.View

/**
 * FormStatusView — shows a color-coded badge for form feedback.
 *
 * States:
 *   Good    (#22C55E green)  — no violation for last 10 frames
 *   Warning (#F59E0B amber)  — violation detected
 *   Error   (#EF4444 red)    — violation persists > 30 frames
 *
 * Call [onFrame] once per camera frame to drive the state machine.
 */
class FormStatusView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
    defStyleAttr: Int = 0
) : View(context, attrs, defStyleAttr) {

    enum class FormState { GOOD, WARNING, ERROR }

    private var state: FormState = FormState.GOOD

    /** Number of consecutive frames with a form violation. */
    private var violationStreak: Int = 0

    /** Number of consecutive frames without a form violation. */
    private var clearStreak: Int = 0

    private val bgPaint  = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL }
    private val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color    = Color.WHITE
        textSize = 36f
        typeface = Typeface.DEFAULT_BOLD
        textAlign = Paint.Align.CENTER
    }

    private val colorGood    = Color.parseColor("#22C55E")
    private val colorWarning = Color.parseColor("#F59E0B")
    private val colorError   = Color.parseColor("#EF4444")

    /**
     * Feed one frame's form result into the state machine.
     * Safe to call from any thread.
     *
     * @param hasViolation  True when the C++ layer reports a form violation.
     */
    fun onFrame(hasViolation: Boolean) {
        if (hasViolation) {
            violationStreak++
            clearStreak = 0
        } else {
            clearStreak++
            violationStreak = 0
        }

        val newState = when {
            violationStreak > 30 -> FormState.ERROR
            violationStreak > 0  -> FormState.WARNING
            // Require 10 consecutive clean frames before returning to GOOD
            clearStreak >= 10    -> FormState.GOOD
            // Stay in WARNING/ERROR until 10 clean frames pass
            else                  -> if (state == FormState.GOOD) FormState.GOOD else state
        }

        if (newState != state) {
            state = newState
            postInvalidate()
        }
    }

    /** Force a state reset — call when exercise or session changes. */
    fun reset() {
        violationStreak = 0
        clearStreak     = 0
        state           = FormState.GOOD
        postInvalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)

        val w = width.toFloat()
        val h = height.toFloat()

        bgPaint.color = when (state) {
            FormState.GOOD    -> colorGood
            FormState.WARNING -> colorWarning
            FormState.ERROR   -> colorError
        }

        canvas.drawRoundRect(RectF(0f, 0f, w, h), 12f, 12f, bgPaint)

        val label = when (state) {
            FormState.GOOD    -> "✓ Good Form"
            FormState.WARNING -> "⚠ Check Form"
            FormState.ERROR   -> "✗ Fix Form"
        }
        canvas.drawText(label, w / 2f, h / 2f + textPaint.textSize / 3f, textPaint)
    }
}
