package com.heardelock.audio

import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin

/** In-place iterative radix-2 complex FFT (size must be a power of two). Double precision for parity with numpy. */
class Fft(private val n: Int) {
    private val cosTable = DoubleArray(n / 2) { cos(2.0 * PI * it / n) }
    private val sinTable = DoubleArray(n / 2) { -sin(2.0 * PI * it / n) }
    private val rev = IntArray(n)

    init {
        require(n > 1 && (n and (n - 1)) == 0) { "FFT size must be a power of two" }
        val bits = Integer.numberOfTrailingZeros(n)
        for (i in 0 until n) rev[i] = Integer.reverse(i) ushr (32 - bits)
    }

    fun transform(re: DoubleArray, im: DoubleArray) {
        for (i in 0 until n) {
            val j = rev[i]
            if (j > i) {
                var t = re[i]; re[i] = re[j]; re[j] = t
                t = im[i]; im[i] = im[j]; im[j] = t
            }
        }
        var size = 2
        while (size <= n) {
            val half = size / 2
            val step = n / size
            var i = 0
            while (i < n) {
                var k = 0
                for (j in i until i + half) {
                    val c = cosTable[k]; val s = sinTable[k]
                    val tr = re[j + half] * c - im[j + half] * s
                    val ti = re[j + half] * s + im[j + half] * c
                    re[j + half] = re[j] - tr; im[j + half] = im[j] - ti
                    re[j] += tr; im[j] += ti
                    k += step
                }
                i += size
            }
            size *= 2
        }
    }

    /** Power spectrum |X[k]|^2 for k = 0..n/2 of a real frame already placed in [re] (im is zeroed). */
    fun powerSpectrum(re: DoubleArray, im: DoubleArray, out: DoubleArray) {
        java.util.Arrays.fill(im, 0.0)
        transform(re, im)
        for (k in 0..n / 2) out[k] = re[k] * re[k] + im[k] * im[k]
    }
}
