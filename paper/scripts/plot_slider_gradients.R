# Predicted against observed context gradients of the replication ratings, per adjective pair.
# Run from paper/ after analysis/slider_gradients.py has written data/slider_gradients.csv.
# Writes figures/slider_gradients.pdf.

suppressPackageStartupMessages({
  library(dplyr)
  library(ggplot2)
  library(readr)
})
source("scripts/csp_figure_style.R")

PRINT_TEXT <- 17
PAIR_LABELS <- c(dimension_color = "Size–colour", dimension_form = "Size–form", color_form = "Colour–form")
VARIANTS <- c("Intermediate", "Without stable order term", "Without informativeness",
              "Without salience", "Global speaker", "Fully incremental speaker")

gradients <- read_csv("data/slider_gradients.csv", show_col_types = FALSE) %>%
  mutate(pair = factor(PAIR_LABELS[pair], levels = PAIR_LABELS),
         variant = factor(variant, levels = rev(VARIANTS)))
observed <- distinct(gradients, pair, observed)

p <- ggplot(gradients, aes(x = estimate, y = variant)) +
  geom_vline(xintercept = 0, colour = CSP_COLORS[["grey"]], linewidth = .4) +
  geom_vline(data = observed, aes(xintercept = observed), colour = CSP_COLORS[["emphasis"]], linewidth = 1.1) +
  geom_errorbar(aes(xmin = lower, xmax = upper), width = 0, orientation = "y",
                colour = CSP_COLORS[["main"]], linewidth = 1) +
  geom_point(size = 2.8, colour = CSP_COLORS[["main"]]) +
  facet_wrap(~ pair, nrow = 1) +
  labs(x = "Context gradient (logits)", y = NULL) +
  theme_csp() +
  theme(axis.text = element_text(size = PRINT_TEXT, colour = CSP_COLORS[["text"]]),
        axis.title.x = element_text(size = PRINT_TEXT + 1, colour = CSP_COLORS[["text"]]),
        strip.text = element_text(size = PRINT_TEXT, face = "bold", colour = CSP_COLORS[["text"]]),
        panel.grid = element_blank(), panel.grid.major = element_blank(), panel.grid.major.y = element_blank(), panel.grid.major.x = element_blank(),
        panel.spacing.x = unit(16, "pt"))

save_csp_pdf(p, "figures/slider_gradients.pdf", 12, 4.2)
