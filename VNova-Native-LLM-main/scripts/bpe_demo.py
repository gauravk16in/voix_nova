from manim import *

class BPEAnimation(Scene):
    def construct(self):
        # Configuration
        RAW_COLOR = BLUE
        MERGE_COLOR = GREEN
        FINAL_COLOR = GOLD
        TEXT_COLOR = WHITE
        
        # Helper to create styled blocks
        def create_block(text, color=RAW_COLOR, width=0.8):
            # Use RoundedRectangle for a more polished look
            box = RoundedRectangle(
                corner_radius=0.1, 
                height=0.8, 
                width=width, 
                fill_opacity=0.3, 
                fill_color=color, 
                stroke_color=color
            )
            label = Text(text, font_size=24, color=TEXT_COLOR)
            # Ensure text fits inside the box
            if label.width > box.width - 0.2:
                label.scale_to_fit_width(box.width - 0.2)
            return VGroup(box, label)

        # 1. Initial State: Raw string "p l a y i n g   p l a y e r"
        raw_chars = ["p", "l", "a", "y", "i", "n", "g", " ", "p", "l", "a", "y", "e", "r"]
        
        phase_label = Text("Phase 1: Raw Bytes (IDs 0-255)", font_size=36).to_edge(UP)
        self.play(Write(phase_label))

        # Create all 14 blocks
        blocks = VGroup(*[create_block(c if c != " " else "_") for c in raw_chars]).arrange(RIGHT, buff=0.1)
        blocks.move_to(ORIGIN)
        
        self.play(FadeIn(blocks, shift=UP))
        self.wait(1)

        # Vocab Counter
        vocab_size = 256
        vocab_counter = Text(f"Vocab Size: {vocab_size}", font_size=32).to_corner(UR)
        self.play(Write(vocab_counter))
        self.wait(1)

        # 2. Step 1: First Merge ('p' + 'l' -> 'pl')
        self.play(phase_label.animate.set_text("Step 1: First Merge ('p' + 'l' -> 'pl')"))
        
        # Indices for 'p' and 'l': (0,1) and (8,9)
        targets = [0, 1, 8, 9]
        for i in targets:
            self.play(blocks[i][0].animate.set_fill(opacity=0.8).set_color(MERGE_COLOR), run_time=0.1)
        self.wait(0.5)

        # Create new merged blocks
        new_pl1 = create_block("pl", color=MERGE_COLOR).move_to(VGroup(blocks[0], blocks[1]).get_center())
        new_pl2 = create_block("pl", color=MERGE_COLOR).move_to(VGroup(blocks[8], blocks[9]).get_center())

        # Animate the sliding together and replacement
        self.play(
            ReplacementTransform(VGroup(blocks[0], blocks[1]), new_pl1),
            ReplacementTransform(VGroup(blocks[8], blocks[9]), new_pl2),
            vocab_counter.animate.set_text("Vocab Size: 257"),
            run_time=1
        )
        
        # Update the blocks list logic for subsequent steps
        # Current list structure: [new_pl1, a, y, i, n, g, " ", new_pl2, a, y, e, r]
        # We manually manage the VGroup for smooth transitions
        remaining_blocks = [
            new_pl1, blocks[2], blocks[3], blocks[4], blocks[5], blocks[6], # playing
            blocks[7], # space
            new_pl2, blocks[10], blocks[11], blocks[12], blocks[13] # player
        ]
        new_blocks_vgroup = VGroup(*remaining_blocks)
        self.play(new_blocks_vgroup.animate.arrange(RIGHT, buff=0.1).move_to(ORIGIN))
        blocks = remaining_blocks # Use list for easier indexing
        self.wait(1)

        # 3. Step 2: Iterative Merging ('a' + 'y' -> 'ay')
        self.play(phase_label.animate.set_text("Step 2: Iterative Merging ('a' + 'y' -> 'ay')"))
        
        # Indices for 'a' and 'y' in the NEW list: (1,2) and (8,9)
        targets = [1, 2, 8, 9]
        for i in targets:
            self.play(blocks[i][0].animate.set_fill(opacity=0.8).set_color(MERGE_COLOR), run_time=0.1)
        self.wait(0.5)

        new_ay1 = create_block("ay", color=MERGE_COLOR).move_to(VGroup(blocks[1], blocks[2]).get_center())
        new_ay2 = create_block("ay", color=MERGE_COLOR).move_to(VGroup(blocks[8], blocks[9]).get_center())

        self.play(
            ReplacementTransform(VGroup(blocks[1], blocks[2]), new_ay1),
            ReplacementTransform(VGroup(blocks[8], blocks[9]), new_ay2),
            vocab_counter.animate.set_text("Vocab Size: 258")
        )
        
        blocks = [blocks[0], new_ay1, blocks[3], blocks[4], blocks[5], blocks[6], blocks[7], new_ay2, blocks[10], blocks[11], blocks[12]]
        new_blocks_vgroup = VGroup(*blocks)
        self.play(new_blocks_vgroup.animate.arrange(RIGHT, buff=0.1).move_to(ORIGIN))
        self.wait(1)

        # Merge 'pl' and 'ay' -> 'play'
        self.play(phase_label.animate.set_text("Step 2: Iterative Merging ('pl' + 'ay' -> 'play')"))
        
        # Indices: (0,1) and (7,8)
        targets = [0, 1, 7, 8]
        for i in targets:
            self.play(blocks[i][0].animate.set_fill(opacity=0.8).set_color(MERGE_COLOR), run_time=0.1)
        self.wait(0.5)

        new_play1 = create_block("play", color=MERGE_COLOR, width=1.2).move_to(VGroup(blocks[0], blocks[1]).get_center())
        new_play2 = create_block("play", color=MERGE_COLOR, width=1.2).move_to(VGroup(blocks[7], blocks[8]).get_center())

        self.play(
            ReplacementTransform(VGroup(blocks[0], blocks[1]), new_play1),
            ReplacementTransform(VGroup(blocks[7], blocks[8]), new_play2),
            vocab_counter.animate.set_text("Vocab Size: 259")
        )
        
        blocks = [new_play1, blocks[2], blocks[3], blocks[4], blocks[5], blocks[6], new_play2, blocks[9], blocks[10]]
        new_blocks_vgroup = VGroup(*blocks)
        self.play(new_blocks_vgroup.animate.arrange(RIGHT, buff=0.1).move_to(ORIGIN))
        self.wait(1)

        # 4. Step 3: Fast-forward to Sub-word Merges
        self.play(phase_label.animate.set_text("Step 3: The End Goal (Sub-word Merges)"))
        self.wait(0.5)

        final_play1 = create_block("play", color=FINAL_COLOR, width=1.5)
        final_ing = create_block("ing", color=FINAL_COLOR, width=1.5)
        final_space = create_block("_", color=FINAL_COLOR, width=0.5)
        final_play2 = create_block("play", color=FINAL_COLOR, width=1.5)
        final_er = create_block("er", color=FINAL_COLOR, width=1.5)

        # Grouping for comparison
        final_group = VGroup(final_play1, final_ing, final_play2, final_er).arrange(RIGHT, buff=0.2).move_to(ORIGIN)

        self.play(
            ReplacementTransform(new_blocks_vgroup, final_group),
            vocab_counter.animate.set_text("Vocab Size: 50,000"),
            run_time=2
        )
        self.wait(2)

        # 5. Final Comparison
        self.play(FadeOut(phase_label), FadeOut(vocab_counter), FadeOut(final_group))
        
        comparison_text = Text("Efficiency: 71% Reduction\nGoal: 50,000 Learned Tokens", 
                               font_size=42, color=WHITE, line_spacing=1.2).to_edge(UP)
        
        original_label = Text("Original: 14 Blocks", font_size=24, color=BLUE).shift(UP*1.5 + LEFT*3.5)
        final_label = Text("VNova Optimized: 4 Blocks", font_size=24, color=GOLD).shift(UP*1.5 + RIGHT*3.5)

        # 14 original blocks
        orig_blocks = VGroup(*[create_block(c if c != " " else "_", color=BLUE, width=0.6) for c in raw_chars]).arrange_in_grid(2, 7, buff=0.1).shift(LEFT*3.5)
        # 4 optimized blocks
        final_blocks = VGroup(
            create_block("play", color=FINAL_COLOR, width=1.2),
            create_block("ing", color=FINAL_COLOR, width=1.2),
            create_block("play", color=FINAL_COLOR, width=1.2),
            create_block("er", color=FINAL_COLOR, width=1.2)
        ).arrange_in_grid(2, 2, buff=0.2).shift(RIGHT*3.5)

        self.play(
            Write(comparison_text),
            FadeIn(original_label), FadeIn(orig_blocks),
            FadeIn(final_label), FadeIn(final_blocks)
        )
        self.wait(3)

        # Final Branding
        vnova_logo = Text("VNova Tokenizer", font_size=48, color=GOLD).to_edge(DOWN)
        self.play(Write(vnova_logo))
        self.wait(2)
