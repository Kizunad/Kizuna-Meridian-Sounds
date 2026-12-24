package dev.kizuna.meridian.sounds;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStreamReader;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.Objects;
import net.fabricmc.api.ModInitializer;
import net.minecraft.core.Registry;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.resources.Identifier;
import net.minecraft.sounds.SoundEvent;

/** 登记库里的全部声音事件。事件名单由 tools/catalog.py 和 sounds.json 一起生成，别处按事件名引用。 */
public final class MeridianSounds implements ModInitializer {
    public static final String MOD_ID = "meridian_sounds";
    private static final String EVENT_LIST = "/meridian_sounds_events.txt";

    @Override
    public void onInitialize() {
        for (String name : names()) {
            Identifier id = id(name);
            Registry.register(BuiltInRegistries.SOUND_EVENT, id, SoundEvent.createVariableRangeEvent(id));
        }
    }

    /** 按事件名取，例如 {@code get("hit.parry")}；名字写错当场报错，不静默没声。 */
    public static SoundEvent get(String name) {
        SoundEvent event = BuiltInRegistries.SOUND_EVENT.getValue(id(name));
        return Objects.requireNonNull(event, () -> "音效库里没有这个事件：" + name);
    }

    public static Identifier id(String name) {
        return Identifier.fromNamespaceAndPath(MOD_ID, name);
    }

    /** 名单里的全部事件名。 */
    public static List<String> names() {
        var stream = Objects.requireNonNull(MeridianSounds.class.getResourceAsStream(EVENT_LIST), EVENT_LIST);
        try (var reader = new BufferedReader(new InputStreamReader(stream, StandardCharsets.UTF_8))) {
            return reader.lines().filter(line -> !line.isBlank()).toList();
        } catch (IOException failure) {
            throw new UncheckedIOException(failure);
        }
    }
}
