function [mean_val, out_val, count] = fcn(data, mean_prev, out_prev, count_prev)
    n = 10;                   % окно усреднения
    alpha = 0.1;              % коэффициент EMA

    persistent prev_filtered
    if isempty(prev_filtered)
        prev_filtered = data;
    end

    % EMA-фильтрация
    beta = 0.1;
    filtered = beta * data + (1 - beta) * prev_filtered;
    prev_filtered = filtered;

    % Скользящее усреднение
    smoothed = alpha * filtered + (1 - alpha) * mean_prev;
    count = count_prev + 1;
    out_val = out_prev + smoothed;

    if count > n
        mean_val = out_val / (n + 1);
        out_val = smoothed;
        count = 1;
    else
        mean_val = mean_prev;
    end

    % Ограничение диапазона
    out_val = sign(out_val) * min(abs(out_val), 1e6);
end
