# Fonts

The app draws its text with these three families, built into the binary so it looks the same on every machine.

| File | Family | Used for |
| --- | --- | --- |
| `InstrumentSerif-Regular.ttf` | Instrument Serif | Screen titles |
| `InstrumentSans-Regular.ttf`, `InstrumentSans-Medium.ttf` | Instrument Sans | Words |
| `IBMPlexMono-Regular.ttf` | IBM Plex Mono | Numbers, labels and code |

Each is under the SIL Open Font License 1.1, in the `OFL-*.txt` file beside it. They were taken unchanged from Google Fonts.

To draw with other fonts, set `EM_VIEW_FONT`, `EM_VIEW_UI_FONT`, `EM_VIEW_UI_FONT_BOLD` or `EM_VIEW_TITLE_FONT` to the path of a `.ttf` or `.otf` file.
