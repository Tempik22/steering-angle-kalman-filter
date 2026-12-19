function [sin1n, cos1n, cos2n, sin2n, angle, amp] = fcn(amr_sin1, amr_cos1, amr_sin2, amr_cos2, K)
    Q_kalman = 0.00085;
    R_kalman = 0.005;
    persistent x_sincos P_sincos angle_prev
    if isempty(x_sincos)
        x_sincos = [amr_sin1; amr_cos1];
        P_sincos = eye(2);
        angle_prev = 0;
    end

    %норма амплитуд
    amp1 = sqrt(amr_sin1^2 + amr_cos1^2);
    amp2 = sqrt(amr_sin2^2 + amr_cos2^2);
    norm_coeff1 = max(amp1, 0.05);
    norm_coeff2 = max(amp2, 0.1);
    sin1n = amr_sin1 / norm_coeff1;
    cos1n = amr_cos1 / norm_coeff1;
    sin2n = amr_sin2 / norm_coeff2;
    cos2n = amr_cos2 / norm_coeff2;

    %филтр калмана
    A = eye(2);  % Матрица перехода
    Q = eye(2) * Q_kalman;
    R = eye(2) * R_kalman;

    %предикт
    x_sincos = A * x_sincos;
    P_sincos = A * P_sincos * A' + Q;

    %коррекция
    H = eye(2);
    z = [sin1n; cos1n];
    y = z - H * x_sincos;
    S = H * P_sincos * H' + R;
    K_gain = P_sincos * H' / S;
    x_sincos = x_sincos + K_gain * y;
    P_sincos = (eye(2) - K_gain * H) * P_sincos;

    %расчет угла
    sin_diff = x_sincos(1) * cos2n - x_sincos(2) * sin2n;
    cos_diff = x_sincos(2) * cos2n + x_sincos(1) * sin2n;
    angle = -(atan2(sin_diff, cos_diff) * K/2) * 180/pi;
    amp = sqrt(x_sincos(1)^2 + x_sincos(2)^2);
end
