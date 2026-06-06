// ============================================================================
// Copyright (c) 2024 Qualcomm Innovation Center, Inc. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// ============================================================================

package com.qc.posedetectionYoloNAS

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Typeface
import android.util.AttributeSet
import android.view.View

class FormStatusView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
    defStyleAttr: Int = 0
) : View(context, attrs, defStyleAttr) {

    enum class FormState { GOOD, WARNING, ERROR }

    private var state: FormState = FormState.GOOD
    private var violationStreak: Int = 0
    private var clearStreak: Int = 0

    private val dotPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }
    private val labelPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#66FFFFFF")
        textSize = 18f
        textAlign = Paint.Align.CENTER
    }
    private val statePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textSize = 20f
        typeface = Typeface.DEFAULT_BOLD
        textAlign = Paint.Align.CENTER
    }

    private val colorGood = Color.parseColor("#22C55E")
    private val colorWarning = Color.parseColor("#F59E0B")
    private val colorError = Color.parseColor("#EF4444")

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
            violationStreak > 0 -> FormState.WARNING
            clearStreak >= 10 -> FormState.GOOD
            else -> if (state == FormState.GOOD) FormState.GOOD else state
        }

        if (newState != state) {
            state = newState
            postInvalidate()
        }
    }

    fun reset() {
        violationStreak = 0
        clearStreak = 0
        state = FormState.GOOD
        postInvalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)

        val w = width.toFloat()
        val h = height.toFloat()
        val stateColor = when (state) {
            FormState.GOOD -> colorGood
            FormState.WARNING -> colorWarning
            FormState.ERROR -> colorError
        }

        dotPaint.color = stateColor
        statePaint.color = stateColor
        canvas.drawCircle(w / 2f, 10f, 6f, dotPaint)
        canvas.drawText("FORM", w / 2f, h / 2f + 2f, labelPaint)

        val label = when (state) {
            FormState.GOOD -> "GOOD"
            FormState.WARNING -> "CHECK"
            FormState.ERROR -> "FIX"
        }
        canvas.drawText(label, w / 2f, h - 5f, statePaint)
    }
}
