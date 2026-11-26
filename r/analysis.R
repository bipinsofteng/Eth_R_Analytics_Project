# Five-year stock and ETF performance, risk, and balance-sheet scoring.
# Usage: Rscript analysis.R <history.csv> <fundamentals.csv> <risk-free-rate> <results.csv> <chart.png>

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 5) {
  stop("Usage: Rscript analysis.R <history.csv> <fundamentals.csv> <risk-free-rate> <results.csv> <chart.png>")
}

history <- read.csv(args[1], stringsAsFactors = FALSE)
fundamentals <- read.csv(args[2], stringsAsFactors = FALSE)
risk_free_rate <- suppressWarnings(as.numeric(args[3]))
results_path <- args[4]
chart_path <- args[5]

required <- c("date", "ticker", "asset_type", "adjusted_close", "data_source")
if (!all(required %in% names(history))) {
  stop("Price history CSV is missing required columns.")
}
if (!is.finite(risk_free_rate) || risk_free_rate < 0 || risk_free_rate > 1) {
  stop("Annual risk-free rate must be a decimal from 0 to 1.")
}

history$date <- as.Date(history$date)
history$adjusted_close <- as.numeric(history$adjusted_close)
history <- history[is.finite(history$adjusted_close) & !is.na(history$date), ]
if (nrow(history) == 0) stop("No valid adjusted closing prices were supplied.")

fundamentals$current_ratio <- as.numeric(fundamentals$current_ratio)
fundamentals$debt_to_equity <- as.numeric(fundamentals$debt_to_equity)
fundamentals$roe <- as.numeric(fundamentals$roe)
fundamentals$health_score <- as.numeric(fundamentals$health_score)

health_score <- function(asset_type, current_ratio, debt_to_equity, roe, supplied_score) {
  if (identical(asset_type, "ETF")) return(supplied_score)
  checks <- numeric(0)
  if (is.finite(current_ratio)) checks <- c(checks, current_ratio >= 1.5)
  if (is.finite(debt_to_equity)) checks <- c(checks, debt_to_equity < 1.0)
  if (is.finite(roe)) checks <- c(checks, roe > 0.15)
  if (length(checks) == 0) return(NA_real_)
  mean(checks) * 100
}

tickers <- unique(history$ticker)

performance <- lapply(tickers, function(symbol) {
  rows <- history[history$ticker == symbol, ]
  rows <- rows[order(rows$date), ]
  rows <- rows[!duplicated(rows$date, fromLast = TRUE), ]
  prices <- rows$adjusted_close
  daily_returns <- prices[-1] / prices[-length(prices)] - 1
  daily_returns <- daily_returns[is.finite(daily_returns)]
  span_years <- as.numeric(max(rows$date) - min(rows$date)) / 365.25
  annualized_return <- if (length(prices) >= 2 && span_years > 0) {
    (tail(prices, 1) / prices[1])^(1 / span_years) - 1
  } else NA_real_
  annualized_volatility <- if (length(daily_returns) >= 2) {
    sd(daily_returns) * sqrt(252)
  } else NA_real_
  daily_risk_free <- (1 + risk_free_rate)^(1 / 252) - 1
  sharpe <- if (length(daily_returns) >= 2 && sd(daily_returns) > 0) {
    (mean(daily_returns) - daily_risk_free) / sd(daily_returns) * sqrt(252)
  } else NA_real_

  asset_type <- rows$asset_type[1]
  fundamental <- fundamentals[fundamentals$ticker == symbol, ]
  if (nrow(fundamental)) {
    fundamental <- fundamental[1, ]
    current_ratio <- fundamental$current_ratio
    debt_to_equity <- fundamental$debt_to_equity
    roe <- fundamental$roe
    source <- fundamental$fundamental_source
    supplied_score <- fundamental$health_score
  } else {
    current_ratio <- debt_to_equity <- roe <- supplied_score <- NA_real_
    source <- "not available"
  }

  data.frame(
    ticker = symbol,
    asset_type = asset_type,
    data_source = rows$data_source[1],
    observations = length(prices),
    total_return_pct = (tail(prices, 1) / prices[1] - 1) * 100,
    annualized_return_pct = annualized_return * 100,
    annualized_volatility_pct = annualized_volatility * 100,
    sharpe_ratio = sharpe,
    current_ratio = current_ratio,
    debt_to_equity = debt_to_equity,
    roe_pct = roe * 100,
    health_score_pct = health_score(asset_type, current_ratio, debt_to_equity, roe, supplied_score),
    fundamental_source = source,
    stringsAsFactors = FALSE
  )
})

performance <- do.call(rbind, performance)
performance <- performance[order(performance$asset_type, performance$ticker), ]
write.csv(performance, results_path, row.names = FALSE, na = "")

all_dates <- sort(unique(history$date))
symbols <- unique(history$ticker)
indexed <- matrix(NA_real_, nrow = length(all_dates), ncol = length(symbols))
for (i in seq_along(symbols)) {
  rows <- history[history$ticker == symbols[i], ]
  rows <- rows[order(rows$date), ]
  rows <- rows[!duplicated(rows$date, fromLast = TRUE), ]
  # Rebase each series to 100 at its first available observation.
  indexed[match(rows$date, all_dates), i] <- rows$adjusted_close / rows$adjusted_close[1] * 100
}

palette <- c(
  "#2563eb", "#f7766e", "#d97706", "#7c3aed", "#db2777", "#0891b2",
  "#475569", "#65a30d", "#b45309", "#be123c", "#0284c7", "#9333ea",
  "#059669", "#4f46e5"
)
colors <- rep(palette, length.out = length(symbols))
asset_types <- history$asset_type[match(symbols, history$ticker)]
line_types <- ifelse(asset_types == "ETF", 2, 1)

grDevices::png(chart_path, width = 1600, height = 800, res = 120, bg = "white")
graphics::par(
  mfrow = c(2, 2), mar = c(8, 5, 4, 2), oma = c(2, 1, 3, 1),
  col.axis = "#64748b", col.lab = "#334155", col.main = "#0f172a",
  fg = "#cbd5e1", family = "sans", las = 1, bty = "n", mgp = c(3, 0.8, 0)
)

graphics::matplot(
  all_dates, indexed, type = "n",
  xlab = "Year", ylab = "Growth of 100",
  main = "Price performance", xaxt = "n"
)
years <- seq(
  as.Date(paste0(format(min(all_dates), "%Y"), "-01-01")),
  max(all_dates), by = "year"
)
graphics::axis.Date(1, at = years, format = "%Y", col = "#cbd5e1")
graphics::grid(nx = NA, ny = NULL, col = "#e2e8f0", lty = 1)
graphics::matlines(all_dates, indexed, lty = line_types, lwd = 1.8, col = colors)
graphics::legend(
  "bottom", inset = c(0, -0.52), xpd = NA,
  legend = symbols, col = colors, lty = line_types, lwd = 2,
  cex = 0.78, ncol = 5, bty = "n", text.col = "#334155"
)

valid <- is.finite(performance$annualized_volatility_pct) &
  is.finite(performance$annualized_return_pct)
if (any(valid)) {
  x <- performance$annualized_volatility_pct[valid]
  y <- performance$annualized_return_pct[valid]
  graphics::plot(
    x, y, type = "n",
    xlab = "Annualized volatility (%)", ylab = "Annualized return (%)",
    main = "Risk vs. return",
    xlim = range(x) + c(-1, 1) * max(diff(range(x)), 1) * 0.15,
    ylim = range(y) + c(-1, 1) * max(diff(range(y)), 1) * 0.15
  )
  graphics::grid(col = "#e2e8f0", lty = 1)
  graphics::points(
    x, y, pch = ifelse(performance$asset_type[valid] == "ETF", 17, 19),
    col = colors[match(performance$ticker[valid], symbols)], cex = 1.4
  )
  # Separate nearby ticker labels vertically and connect them to their points.
  limits <- graphics::par("usr")
  label_y <- y
  label_order <- order(y)
  gap <- diff(limits[3:4]) * 0.045
  if (length(label_order) > 1) {
    for (i in 2:length(label_order)) {
      label_y[label_order[i]] <- max(
        label_y[label_order[i]], label_y[label_order[i - 1]] + gap
      )
    }
  }
  label_y <- label_y - max(0, max(label_y) - (limits[4] - gap))
  label_x <- x + diff(limits[1:2]) * 0.018
  graphics::segments(x, y, label_x, label_y, col = "#94a3b8", lwd = 0.7)
  graphics::text(
    label_x, label_y, labels = performance$ticker[valid],
    pos = 4, offset = 0.2, cex = 0.78, col = "#334155"
  )
  graphics::legend(
    "bottom", inset = c(0, -0.47), xpd = NA,
    legend = c("Individual stocks", "ETFs"), pch = c(19, 17),
    col = "#475569", text.col = "#334155", ncol = 2, bty = "n", cex = 0.85
  )
} else {
  graphics::plot.new()
  graphics::title("Risk / return unavailable")
  graphics::text(0.5, 0.5, "Not enough valid price observations.")
}

graphics::mtext(
  "STOCKS & ETFs  |  Five-year comparison", outer = TRUE,
  side = 3, line = 1, adj = 0, font = 2, col = "#0f172a", cex = 1.2
)
source_label <- if (any(grepl("SYNTHETIC", history$data_source))) {
  "SYNTHETIC DEMO DATA - not investment advice"
} else {
  "Source: Yahoo Finance"
}
graphics::mtext(
  paste0(source_label, "  |  Risk-free rate: ", risk_free_rate * 100, "%"),
  outer = TRUE, side = 1, line = 0.5, adj = 0,
  col = "#64748b", cex = 0.85
)
grDevices::dev.off()
