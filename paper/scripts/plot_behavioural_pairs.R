# Design and behavioural figures over all three adjective pairs.
# Run from paper/ after
#   python -m analysis.behavioral_pairs describe   (displays, observed proportions)
#   python -m analysis.behavioral_pairs summarize  (posterior cell summaries)
# Writes figures/design_displays.pdf, figures/design_displays_all.pdf,
#   figures/production_pairs.pdf,
# figures/slider_pairs.pdf and figures/production_pairs_strings.pdf.

suppressPackageStartupMessages({
  library(dplyr)
  library(ggplot2)
  library(patchwork)
  library(readr)
  library(scales)
  library(tidyr)
})

source("scripts/csp_figure_style.R")

PAIR_LABELS <- c(size_colour = "Size–colour", size_form = "Size–form",
                 colour_form = "Colour–form")
# Within each pair: conventionally earlier property sufficient, both, later.
CONTEXT_ORDER <- list(size_colour = c("size", "both", "colour"),
                      size_form = c("size", "both", "form"),
                      colour_form = c("colour", "both", "form"))
CONTEXT_LABELS <- c(size = "Size\nsufficient", colour = "Colour\nsufficient",
                    form = "Form\nsufficient", both = "Both\nnecessary")
DIFFERENCE_COLORS <- c(Small = CSP_COLORS[["accent_dark"]], Large = CSP_COLORS[["main"]])
STIM_COLORS <- c(blue = "#5AB4E5", red = CSP_COLORS[["emphasis"]])

code_levels <- function(data) {
  data %>%
    mutate(
      slot = mapply(function(p, c) match(c, CONTEXT_ORDER[[p]]), pair, context),
      context_label = factor(CONTEXT_LABELS[context], levels = unique(CONTEXT_LABELS)),
      pair = factor(PAIR_LABELS[pair], levels = PAIR_LABELS),
      size_difference = factor(tools::toTitleCase(size_difference), levels = c("Small", "Large"))
    )
}

# Order the x axis within each pair facet by the slot, not alphabetically.
context_axis <- function(data) {
  data %>% mutate(x = reorder(paste(pair, context_label), slot))
}
# Axis labels name only the distinguishing property ("Both" = both necessary).
strip_pair <- function(x) sub("\n.*", "", sub("^[^ ]+ ", "", x))
CONTEXT_AXIS_TITLE <- "Distinguishing property"

# Figures are included at scale .5, and footnote text is 8 pt, so every label
# is at least 17 pt at the saved size.
PRINT_TEXT <- 17
PRINT_TITLE <- 18
theme_print <- function() {
  theme_csp() +
    theme(axis.text.x = element_text(size = PRINT_TEXT, colour = CSP_COLORS[["text"]]),
          axis.text.y = element_text(size = PRINT_TEXT, colour = CSP_COLORS[["text"]]),
          axis.title.x = element_text(size = PRINT_TITLE, colour = CSP_COLORS[["text"]]),
          axis.title.y = element_text(size = PRINT_TITLE, colour = CSP_COLORS[["text"]]),
          legend.text = element_text(size = PRINT_TEXT, colour = CSP_COLORS[["text"]]),
          legend.title = element_text(size = PRINT_TEXT, colour = CSP_COLORS[["text"]]),
          strip.text = element_text(size = PRINT_TEXT, face = "bold", colour = CSP_COLORS[["text"]]),
          plot.tag = element_text(size = 20, face = "bold", colour = CSP_COLORS[["text"]]),
          panel.spacing.x = unit(16, "pt"), panel.spacing.y = unit(14, "pt"))
}

# -----------------------------------------------------------------------------
# Figure 1 (main text): size-colour displays, crossing the distinguishing
# property with the size difference. Appendix figure: all nine displays.
# -----------------------------------------------------------------------------
# Stickers are drawn as polygons in data units on a 2 x 3 grid, so that their
# sizes stay legible at print size; the radius is compressed towards a floor.
displays <- read_csv("data/display_examples.csv", show_col_types = FALSE) %>%
  code_levels() %>%
  mutate(x = position %% 3, y = -(position %/% 3), radius = .14 + .031 * size)

sticker_outline <- function(form, x, y, radius) {
  if (form == "circle") {
    angle <- seq(0, 2 * pi, length.out = 61)
    data.frame(px = x + radius * cos(angle), py = y + radius * sin(angle))
  } else {
    side <- .89 * radius
    data.frame(px = x + c(-1, 1, 1, -1) * side, py = y + c(-1, -1, 1, 1) * side)
  }
}

sticker_polygons <- function(data) {
  data %>%
    mutate(sticker = row_number()) %>%
    group_by(sticker) %>%
    group_modify(~ cbind(.x, sticker_outline(.x$form, .x$x, .x$y, .x$radius))) %>%
    ungroup()
}

display_panel <- function(data) {
  ggplot(data, aes(x = x, y = y)) +
    geom_tile(data = filter(data, target), width = .96, height = .96, fill = NA,
              colour = CSP_COLORS[["text"]], linewidth = .8) +
    geom_polygon(data = sticker_polygons(data), aes(x = px, y = py, group = sticker, fill = colour),
                 colour = CSP_COLORS[["text"]], linewidth = .3) +
    scale_fill_manual(values = STIM_COLORS, guide = "none") +
    coord_fixed(xlim = c(-.5, 2.5), ylim = c(-1.5, .5), expand = FALSE) +
    theme_void() +
    theme(strip.text = element_text(size = PRINT_TEXT, colour = CSP_COLORS[["text"]], margin = margin(3, 3, 5, 3)),
          strip.text.y.left = element_text(angle = 90),
          panel.background = element_rect(fill = "grey97", colour = NA),
          panel.spacing = unit(10, "pt"),
          plot.tag = element_text(size = 20, face = "bold", colour = CSP_COLORS[["text"]]))
}

context_strip <- function(x) gsub("\n", " ", x)
difference_strip <- function(x) paste(x, "size\ndifference")

p_design <- display_panel(filter(displays, pair == PAIR_LABELS[["size_colour"]]) %>%
                            mutate(context_label = reorder(context_label, slot))) +
  facet_grid(size_difference ~ context_label, switch = "y",
             labeller = labeller(context_label = context_strip, size_difference = difference_strip))
save_csp_pdf(p_design, "figures/design_displays.pdf", 9.6, 5.6)

p_all <- display_panel(filter(displays, size_difference == "Large") %>% mutate(slot = factor(slot))) +
  geom_text(aes(x = 1, y = .72, label = context_strip(context_label)),
            data = ~ distinct(.x, pair, slot, context_label),
            size = PRINT_TEXT / .pt, colour = CSP_COLORS[["text"]]) +
  coord_fixed(xlim = c(-.5, 2.5), ylim = c(-1.5, .95), expand = FALSE) +
  facet_grid(pair ~ slot, switch = "y") +
  theme(strip.text.x = element_blank(), strip.text.y.left = element_text(angle = 90, face = "bold"))
save_csp_pdf(p_all, "figures/design_displays_all.pdf", 9.6, 8.6)

# -----------------------------------------------------------------------------
# Figure 2: production, selection (A) and size-first ordering in the size pairs (B).
# -----------------------------------------------------------------------------
selection <- read_csv("data/production_pairs_selection.csv", show_col_types = FALSE) %>%
  code_levels() %>% context_axis() %>%
  mutate(measure = factor(measure, levels = c("omission", "redundant", "minimal"),
                          labels = c("Underinformative", "Overinformative (redundant)", "Exactly informative")))

p_selection <- ggplot(selection, aes(x = x, y = mean, fill = measure)) +
  geom_col(width = .7, colour = "white", linewidth = .2) +
  facet_grid(size_difference ~ pair, scales = "free_x", labeller = labeller(size_difference = difference_strip)) +
  scale_x_discrete(labels = strip_pair) +
  scale_y_continuous(labels = percent_format(accuracy = 1), breaks = seq(0, 1, .5),
                     expand = expansion(mult = c(0, .01))) +
  scale_fill_manual(values = c(CSP_COLORS[["grey"]], CSP_COLORS[["gold"]], CSP_COLORS[["main"]]),
                    name = NULL, guide = guide_legend(reverse = TRUE, nrow = 1)) +
  labs(x = NULL, y = "Proportion of responses", tag = "A") +
  theme_print() +
  theme(legend.position = "top", legend.justification = "left", panel.grid.major.x = element_blank(),
        panel.spacing.y = unit(24, "pt"))

cells <- read_csv("data/behavioural_pairs_cells.csv", show_col_types = FALSE) %>%
  code_levels() %>% context_axis()

interval_panel <- function(data, y_label, tag, hline = NULL) {
  dodge <- position_dodge(width = .4)
  ggplot(data, aes(x = x, y = median, colour = size_difference, group = size_difference)) +
    { if (!is.null(hline)) geom_hline(yintercept = hline, linetype = "dashed",
                                     colour = CSP_COLORS[["text"]], linewidth = .5) } +
    geom_line(linewidth = .8, position = dodge) +
    geom_errorbar(aes(ymin = lower, ymax = upper), width = .15, linewidth = .7, position = dodge) +
    geom_point(size = 3.2, position = dodge) +
    scale_x_discrete(labels = strip_pair) +
    scale_colour_manual(values = DIFFERENCE_COLORS, name = "Size difference") +
    labs(x = CONTEXT_AXIS_TITLE, y = y_label, tag = tag) +
    theme_print() +
    theme(legend.position = "top", panel.grid.minor = element_blank())
}

p_order <- interval_panel(filter(cells, fit == "production_size_first"),
                          "Proportion with\nsize first", "B") +
  facet_wrap(~ pair, nrow = 1, scales = "free_x") +
  scale_y_continuous(labels = percent_format(accuracy = 1), limits = c(0, 1), breaks = c(0, .5, 1))

production <- p_selection / (plot_spacer() + p_order + plot_spacer() + plot_layout(widths = c(.5, 2, .5))) +
  plot_layout(heights = c(1.6, 1))
save_csp_pdf(production, "figures/production_pairs.pdf", 10, 9.8)

# -----------------------------------------------------------------------------
# Figure 3: slider ratings in the original study and the replication.
# -----------------------------------------------------------------------------
slider <- cells %>%
  filter(fit %in% c("study2a_slider", "study2b_slider")) %>%
  mutate(study = factor(fit, levels = c("study2a_slider", "study2b_slider"),
                        labels = c("Slider\nstudy", "Replication")))

# Name the order each end of the rating scale favours, per pair.
POLE_Y <- c(top = .54, bottom = -.32)
slider_poles <- tibble(
  pair = factor(PAIR_LABELS, levels = PAIR_LABELS),
  top = c("Size first", "Size first", "Colour first"),
  bottom = c("Colour first", "Form first", "Form first")
) %>%
  pivot_longer(c(top, bottom), names_to = "end", values_to = "label") %>%
  mutate(y = POLE_Y[end], vjust = ifelse(end == "top", 1, 0)) %>%
  crossing(study = levels(slider$study)) %>%
  mutate(study = factor(study, levels = levels(slider$study)))

p_slider <- interval_panel(slider, "Order preference\n(centred rating)", NULL, hline = 0) +
  geom_text(data = slider_poles, aes(x = -Inf, y = y, label = label, vjust = vjust),
            hjust = -.06, size = PRINT_TEXT / .pt, fontface = "italic",
            colour = CSP_COLORS[["text"]], inherit.aes = FALSE) +
  facet_grid(study ~ pair, scales = "free_x") +
  scale_y_continuous(breaks = c(-.2, 0, .2, .4), limits = c(-.33, .55))
save_csp_pdf(p_slider, "figures/slider_pairs.pdf", 10, 6.6)

# -----------------------------------------------------------------------------
# Appendix figure: full distribution of produced strings.
# -----------------------------------------------------------------------------
STRING_LABELS <- c(D = "S", C = "C", F = "F")
strings <- read_csv("data/production_pairs_strings.csv", show_col_types = FALSE) %>%
  code_levels() %>%
  group_by(measure) %>% filter(max(mean) >= .02) %>% ungroup() %>%
  mutate(string = sapply(strsplit(measure, ""), function(s) paste(STRING_LABELS[s], collapse = "")),
         string = factor(string, levels = rev(sort(unique(string)))),
         panel = factor(paste0(pair, ": ", gsub("\n", " ", tolower(context_label))),
                        levels = unique(paste0(pair, ": ", gsub("\n", " ", tolower(context_label)))[order(pair, slot)])))

p_strings <- ggplot(strings, aes(x = mean, y = string, fill = size_difference)) +
  geom_col(position = position_dodge(width = .75), width = .65) +
  geom_errorbar(aes(xmin = pmax(0, lower), xmax = pmin(1, upper)), orientation = "y",
                position = position_dodge(width = .75), width = .3, linewidth = .5) +
  facet_wrap(~ panel, ncol = 3, labeller = labeller(panel = function(x) sub(": ", ":\n", x))) +
  scale_fill_manual(values = DIFFERENCE_COLORS, name = "Size difference") +
  scale_x_continuous(labels = percent_format(accuracy = 1), breaks = c(0, .4, .8),
                     limits = c(0, .92), expand = expansion(mult = c(0, 0))) +
  labs(x = "Proportion of responses", y = "Produced adjective string") +
  theme_print() +
  theme(legend.position = "top", panel.grid.major.y = element_blank(), panel.spacing.x = unit(24, "pt"),
        strip.text = element_text(size = PRINT_TEXT, face = "plain"))
save_csp_pdf(p_strings, "figures/production_pairs_strings.pdf", 11, 14)

cat("Wrote behavioural pair figures.\n")
