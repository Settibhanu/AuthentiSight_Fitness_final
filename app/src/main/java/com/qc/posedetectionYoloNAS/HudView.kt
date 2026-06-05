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
import kotlin.math.max

/**
 * HudView — Performance overlay showing NPU vs CPU inference times
 * and speedup ratio.  Refreshes every 100 ms (10 Hz) via [updateMetrics].
 */
class HudView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
    defStyleAttr: Int = 0
) : View(context, attrs, defStyleAttr) {

    // ---- Data ---------------------------------------------------------------

    /** NPU inference time in milliseconds. */
    private var npuMs: Float = 0f

    /** CPU fallback time in milliseconds (computed asynchronously). */
    private var cpuMs: Float = 0f

    // ---- Paints -------------------------------------------------------------

    private val bgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color  = Color.parseColor("#CC000000") // semi-transparent black
        style  = Paint.Style.FILL
    }

    private val labelPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color    = Color.WHITE
        textSize = 28f
        typeface = Typeface.DEFAULT_BOLD
    }

    private val valuePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color    = Color.WHITE
        textSize = 28f
    }

    private val npuBarPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#22C55E") // green
        style = Paint.Style.FILL
    }

    private val cpuBarPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#F59E0B") // amber
        style = Paint.Style.FILL
    }

    private val trackPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#444444")
        style = Paint.Style.FILL
    }

    // ---- Update -------------------------------------------------------------

    /**
     * Update displayed metrics.  Safe to call from any thread —
     * it posts [invalidate] on the UI thread.
     *
     * @param npuMs  NPU inference time in milliseconds.
     * @param cpuMs  CPU reference time in milliseconds.
     */
    fun updateMetrics(npuMs: Float, cpuMs: Float) {
        this.npuMs = npuMs
        this.cpuMs = cpuMs
        postInvalidate()
    }

    // ---- Draw ---------------------------------------------------------------

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)

        val w = width.toFloat()
        val padding = 16f
        val rowH    = 48f
        val totalH  = padding * 3 + rowH * 2 + 40f  // two rows + speedup text

        // Background
        canvas.drawRoundRect(
            RectF(0f, 0f, w, totalH),
            12f, 12f, bgPaint
        )

        val barMaxW = w - padding * 2 - 110f  // reserve space for label + value
        val barH    = 18f
        val barTop1 = padding + (rowH - barH) / 2f
        val barTop2 = padding + rowH + padding + (rowH - barH) / 2f

        val maxTime = max(max(npuMs, cpuMs), 1f)

        // ---- Row 1: NPU ---------------------------------------------------
        canvas.drawText("NPU", padding, barTop1 + barH, labelPaint)
        val barX = padding + 80f
        canvas.drawRoundRect(RectF(barX, barTop1, barX + barMaxW, barTop1 + barH), 6f, 6f, trackPaint)
        val npuW = (npuMs / maxTime) * barMaxW
        canvas.drawRoundRect(RectF(barX, barTop1, barX + npuW, barTop1 + barH), 6f, 6f, npuBarPaint)
        canvas.drawText("%.1f ms".format(npuMs), barX + barMaxW + 6f, barTop1 + barH, valuePaint)

        // ---- Row 2: CPU ---------------------------------------------------
        canvas.drawText("CPU", padding, barTop2 + barH, labelPaint)
        canvas.drawRoundRect(RectF(barX, barTop2, barX + barMaxW, barTop2 + barH), 6f, 6f, trackPaint)
        val cpuW = (cpuMs / maxTime) * barMaxW
        canvas.drawRoundRect(RectF(barX, barTop2, barX + cpuW, barTop2 + barH), 6f, 6f, cpuBarPaint)
        canvas.drawText("%.1f ms".format(cpuMs), barX + barMaxW + 6f, barTop2 + barH, valuePaint)

        // ---- Speedup ------------------------------------------------------
        val speedupY = padding + rowH * 2 + padding + 32f
        val ratio = if (npuMs > 0f) cpuMs / npuMs else 0f
        canvas.drawText("Speedup: %.1f×".format(ratio), padding, speedupY, valuePaint)
    }
}
