# Simulation figure by source: how much each context-specific source gives
# size-first order an advantage for the listener, for the global, intermediate
# and fully incremental speaker choosing among all fifteen utterances, under the
# semantic parameter grid (averaged over the grid).
# Discriminatory strength is the advantage with informativeness only and
# context-fixed semantics; composition and availability are paired changes
# from that baseline, without the stable order term.
# Run from paper/. Data: the crossed convention-salience run in
# ../analysis/summaries/hkappa_ablation/sim.

suppressPackageStartupMessages({library(ggplot2); library(dplyr); library(readr)})
source("scripts/csp_figure_style.R")

sim_dir <- "../analysis/summaries/hkappa_ablation/sim"
speakers <- c(global = "Global", intermediate = "Intermediate", incremental = "Fully\nincremental")
sources <- c("Discriminatory strength", "Hierarchical composition", "Availability")
panels <- c(grid = "Semantic parameter grid")

ctx <- read_csv(file.path(sim_dir, "context_summary_overall.csv"), show_col_types = FALSE)
pair <- read_csv(file.path(sim_dir, "paired_contrasts_overall.csv"), show_col_types = FALSE)

baseline <- ctx %>%
  filter(metric == "listener_advantage", semantics == "fixed", support == "fifteen",
         order == "neutral", salience == "none") %>%
  mutate(source = sources[1])
composition <- pair %>%
  filter(contrast == "updating_minus_fixed", support == "fifteen",
         order == "neutral", salience == "none") %>%
  mutate(source = sources[2])
availability <- pair %>%
  filter(contrast == "salient_minus_none", semantics == "fixed", support == "fifteen",
         order == "neutral") %>%
  mutate(source = sources[3])

d <- bind_rows(baseline, composition, availability) %>%
  filter(parameter_set %in% names(panels)) %>%
  transmute(panel = factor(panels[parameter_set], levels = panels),
            speaker = factor(speakers[architecture], levels = speakers),
            source = factor(source, levels = sources),
            estimate = 100 * mean, mcse = 100 * mcse)
stopifnot(nrow(d) == 9)
write_csv(d, "data/simulation_sources.csv")

dodge <- position_dodge(width = .78)
p <- ggplot(d, aes(x = speaker, y = estimate, fill = source)) +
  geom_hline(yintercept = 0, colour = CSP_COLORS[["text"]], linewidth = .4) +
  geom_col(position = dodge, width = .72) +
  geom_errorbar(aes(ymin = estimate - 1.96 * mcse, ymax = estimate + 1.96 * mcse),
                position = dodge, width = .2, colour = CSP_COLORS[["text"]], linewidth = .4) +
  scale_fill_manual(values = c(CSP_COLORS[["main"]], CSP_COLORS[["emphasis"]], CSP_COLORS[["gold_dark"]]),
                    name = NULL) +
  scale_y_continuous(expand = expansion(mult = c(.05, .08))) +
  labs(x = NULL, y = "Size-first advantage\n(percentage points)") +
  theme_csp() +
  theme(legend.position = "bottom", panel.grid.major.x = element_blank())
save_csp_pdf(p, "figures/simulation_sources.pdf", width = 7.5, height = 4.6)
