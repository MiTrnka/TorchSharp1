// NuGet libtorch-cpu a TorchSharp

// Výpis predikcí (pokusů o výsledek) a chyby pro aktuální epochu
using TorchSharp;
using static System.Net.Mime.MediaTypeNames;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;

// NEURONOVÁ SÍŤ PRO KLASIFIKACI KVĚTIN IRIS

//Jak tento kód funguje uvnitř:
//Struktura sítě: Používáme dvě skryté vrstvy s 16 neurony. To dává síti dostatečnou kapacitu pro "pochopení" hranic mezi druhy Iris, které nejsou úplně jednoznačné.
//CrossEntropyLoss: Tato funkce je v klasifikaci klíčová. Neříká jen "je to špatně", ale pracuje s logikou: "S jakou jistotou jsi trefil správnou kategorii oproti ostatním?"
//ArgMax: Výstup sítě jsou 3 čísla (např. [-1.2, 4.5, 0.8]). Funkce argmax vybere index toho nejvyššího (v tomto případě index 1, což odpovídá Iris-versicolor).
//no_grad(): Při samotném používání (inference) už nepotřebujeme, aby si počítač pamatoval historii výpočtů pro gradienty. Tím šetříme paměť i procesor.

// --- 1. PŘÍPRAVA A NAČTENÍ DAT ---

var filePath = @"c:\git\dataset.txt";

// Slovník upraven tak, aby přesně odpovídal názvům ve tvém souboru (bez uvozovek)
var labelMapping = new Dictionary<string, long> {
    { "Setosa", 0 },
    { "Versicolor", 1 },
    { "Virginica", 2 }
};

var lines = File.ReadAllLines(filePath);
var inputsList = new List<float>();
var labelsList = new List<long>();

// Naplníme seznamy vstupů (inputsList - rozměry květin) a cílů (labelsList - 0, 1, 2)
// Začínáme od indexu 1, abychom přeskočili první řádek s hlavičkou
for (int i = 1; i < lines.Length; i++)
{
    var line = lines[i];
    if (string.IsNullOrWhiteSpace(line)) continue;

    // Rozdělíme řádek a odstraníme případné uvozovky kolem hodnot
    var parts = line.Split(',').Select(p => p.Trim(' ', '"')).ToArray();

    try
    {
        // Načtení 4 číselných vlastností
        for (int j = 0; j < 4; j++)
        {
            inputsList.Add(float.Parse(parts[j], System.Globalization.CultureInfo.InvariantCulture));
        }

        // Načtení názvu a převod na číslo
        var labelName = parts[4];
        labelsList.Add(labelMapping[labelName]);
    }
    catch (Exception ex)
    {
        Console.WriteLine($"Chyba na řádku {i + 1}: {ex.Message}");
    }
}

// Výpočet skutečného počtu načtených řádků (bez hlavičky a prázdných řádků)
int rowCount = labelsList.Count;
// Převod seznamů na tensory
var xData = tensor(inputsList.ToArray(), [rowCount, 4]);
var yTarget = tensor(labelsList.ToArray(), [rowCount]);




// --- 2. INICIALIZACE KOMPONENT ---

// Vytvoření instance naší neuronové sítě
var model = new IrisNetwork();
// Inicializace optimizeru Adam s modelem a učící rychlostí 0.01, Kde Adam je pokročilejší než základní SGD a to v tom, že adaptivně mění učící rychlost pro každou váhu na základě historických gradientů.
var optimizer = optim.Adam(model.parameters(), lr: 0.01);
var lossFunction = CrossEntropyLoss();

Console.WriteLine($"Načteno {rowCount} řádků. Zahajuji trénink...");



// --- 3. TRÉNINKOVÝ CYKLUS ---

for (int epoch = 1; epoch <= 300; epoch++)
{
    // Nastavení modelu do tréninkového režimu (aktivuje dropout - nastaveno jako vrstva v modelu IrisNetwork, batchnorm apod. pokud jsou použity)
    model.train();
    // Provedení dopředného průchodu (forward pass), jedním maticovým (tensorovým) výpočtem získáme predikce pro všechny vstupy najednou
    var prediction = model.forward(xData);

    // Vypočítá jedno jediné číslo (Loss) - (vypočítá chybu pro každou položku a tato čísla zprůměruje do toho jednoho celkového).
    // Toto číslo reprezentuje celkovou nespokojenost systému. Čím je toto číslo vyšší, tím více se síť mýlí.
    var loss = lossFunction.forward(prediction, yTarget);

    // Resetování gradientů před zpětným chodem
    optimizer.zero_grad();

    // Zpětný chod pro výpočet gradientů
    // Tento příkaz "rozebere" vypočítanou chybu(Loss,číslo viz výše) a pošle ji zpátky sítí.
    // - U každé jedné váhy v celém modelu vypočítá její vlastní podíl na chybě.
    // - Tento podíl(směr a sílu změny) zapíše do té kapsy .grad u každé váhy.
    // - Pozor: V tomto kroku mají váhy v paměti stále původní hodnoty
    loss.backward();

    // Aktualizace všechny váhy na základě vypočtených gradientů z předchozího kroku
    optimizer.step();

    if (epoch % 50 == 0)
    {
        Console.WriteLine($"Epocha: {epoch:D3} | Aktuální chyba: {loss.item<float>():F4}");
    }
}



// --- 4. POUŽITÍ NATRÉNOVANÉ SÍTĚ ---

Console.WriteLine("\n--- Předpověď pro novou květinu ---");

// Testovací data (zkusíme první řádek z tvého souboru: 5.1, 3.5, 1.4, 0.2)
float[] newFlowerData = [5.1f, 3.5f, 1.4f, 0.21f]; //SETOSA
//float[] newFlowerData = [6f, 3f, 4.8f, 1.8f]; //VIRGINICA
//float[] newFlowerData = [6.2f, 2.2f, 4.5f, 1.5f]; //Versicolor

var testInput = tensor(newFlowerData, [1, 4]);

model.eval();
using var noGrad = no_grad();

// Provedení předpovědi, v output je matice s logity (pravděpodobnosti) pro každý druh květiny
var output = model.forward(testInput);
// Získání indexu s nejvyšší hodnotou (pravděpodobností) (predikce druhu květiny)
var predictedIndex = output.argmax(1).item<long>();

// Vyhledání názvu podle indexu
var flowerName = labelMapping.First(x => x.Value == predictedIndex).Key;

Console.WriteLine($"Vstupní data: {string.Join(", ", newFlowerData)}");
Console.WriteLine($"Předpovězený druh: {flowerName}");



// --- 5. DEFINICE TŘÍDY ---

// Třída dědí z Module<Tensor, Tensor>, což znamená, že tato komponenta 
// přijímá na vstupu Tensor (matice čísel) a vrací Tensor (výsledek).
class IrisNetwork : Module<Tensor, Tensor>
{
    // Toto je kontejner, který drží všechny vrstvy sítě pohromadě.
    private readonly Module<Tensor, Tensor> _layers;

    public IrisNetwork() : base("IrisClassifier")
    {
        // base("IrisClassifier") dává modelu vnitřní jméno.
        // To je důležité při ukládání na disk nebo ladění – TorchSharp toto jméno
        // používá jako prefix pro všechny váhy (např. "IrisClassifier.layers.0.weight").

        // Sequential je "stavebnice", která zajistí, že data budou protékat 
        // vrstvami přesně v tom pořadí, v jakém jsou definovány níže.
        _layers = Sequential(

            // První vrstva (Vstupní): Linear(4, 16)
            // 4: Počet vstupních příznaků (Features). Musí přesně odpovídat počtu sloupců v datasetu.
            // 16: Počet neuronů v této vrstvě. Je to "šířka" sítě. Čím více neuronů, tím složitější 
            // vztahy může síť zachytit, ale hrozí, že se data jen "nabifluje" (overfitting).
            Linear(4, 16),

            // Aktivační funkce ReLU (Rectified Linear Unit):
            // Je to filtr, který propustí kladná čísla a záporná změní na nulu. 
            // Bez tohoto "zlomu" by síť byla jen jedna velká lineární rovnice a nedokázala 
            // by se naučit složitější než úplně přímkové vztahy.
            // Alternativy: Sigmoid (vhodné pro pravděpodobnost 0-1) nebo Tanh.
            ReLU(),

            // Nyní náhodně vypínáme 20 % signálů jdoucích z první vrstvy, toto vypnutí nastane příkazem model.train() v tréninkové smyčce výše na začátku každé epochy.
            Dropout(0.2),

            // Druhá vrstva (Skrytá): Linear(16, 16)
            // Všimni si, že první číslo (16) musí odpovídat výstupu předchozí vrstvy. 
            // Tato vrstva už nevidí surová data, ale "abstraktní příznaky", které vytvořila vrstva první.
            Linear(16, 16),
            ReLU(),

            // Třetí vrstva (Výstupní): Linear(16, 3)
            // 3: Počet výstupů. Musí odpovídat počtu kategorií, které klasifikujeme (Setosa, Versicolor, Virginica).
            // Výstupem jsou 3 čísla (logity) – čím vyšší číslo na daném indexu, tím více si síť myslí, že jde o daný druh.
            Linear(16, 3)
        );

        // RegisterComponents je kritický příkaz. Říká TorchSharp: "Prohledej tuto třídu 
        // a najdi všechny pod-moduly (vrstvy)". Bez toho by volání optimizeru (model.parameters()) 
        // nenašlo žádné váhy k trénování a síť by zůstala navždy náhodná.
        RegisterComponents();
    }

    // override forward je "vstupní brána" pro data.
    // Když v Program.cs zavoláš model.forward(input), provede se tento kód.
    // Jednoduše pošle data do našeho řetězce vrstev (_layers).
    public override Tensor forward(Tensor input) => _layers.forward(input);
}





















/*
// LINEÁRNÍ REGRESE - JEDEN NEURON - NÁSOBENÍ - NAJDE HODNOTU, ČÍM BYLO NÁSOBENO V TRENINKOVÝCH DATECH
// --- 1. PŘÍPRAVA DAT (ZDROJ PRAVDY) ---
// xData: Vstupy, které tečou DO modelu.
// yTarget: Cíle, které porovnáváme s výstupem modelu pro zjištění chyby.
var xData = tensor(new float[] { 2, 8, 7, 6, 3 }, [5, 1]);
var yTarget = tensor(new float[] { 6, 24, 21, 18, 9 }, [5, 1]);

// --- 2. ARCHITEKTURA (DRŽITEL VAH) ---
// Vytvoříme model (neuron). Uvnitř tohoto objektu 'model' je v paměti vyhrazeno 
// místo pro váhu 'weight'. Tato váha je objekt typu Parameter (speciální Tensor).
var model = nn.Linear(1, 1, hasBias: false);

// --- 3. KONFIGURACE (PROPOJENÍ KOMPONENT) ---
double learningRate = 0.01;

// KLÍČOVÝ MOMENT: Optimizeru předáváme 'model.parameters()'. 
// Tím si optimizer uloží vnitřní REFERENCE (ukazatele) na váhy v modelu. 
// Od teď optimizer "ví", na které proměnné v paměti má v budoucnu sáhnout.
var optimizer = optim.SGD(model.parameters(), learningRate);

// Definujeme pravítko, kterým budeme měřit vzdálenost mezi odhadem a realitou.
var lossFunction = nn.MSELoss();


// --- 4. TRÉNINKOVÝ CYKLUS (PROCES UČENÍ) ---
for (int epoch = 1; epoch <= 15; epoch++)
{
    // A. DOPŘEDNÝ CHOD (VÝPOČET ODHADU)
    // Data (xData) proženeme skrze model (váhy). 
    // Výsledek 'prediction' si pamatuje celou cestu (graf), jak vznikl.
    var prediction = model.forward(xData);

    // B. VÝPOČET CHYBY (LOSS)
    // lossFunction vezme 'prediction' a 'yTarget' a vypočítá jedno číslo (chybu).
    // Objekt 'loss' v sobě nese informaci o tom, jak moc se prediction lišila od cíle.
    var loss = lossFunction.forward(prediction, yTarget);

    var predictionArray = prediction.data<float>().ToArray();
    Console.WriteLine($"Epocha {epoch}: Váha: {model.weight.item<float>():F4}  Predikce: [{string.Join(", ", predictionArray.Select(v => v.ToString("F2")))}], Ztráta: {loss.item<float>():F4}");


    // C. RESETOVÁNÍ GRADIENTŮ (VYČIŠTĚNÍ "KAPES")
    // Každá váha v modelu má v sobě skrytou "kapsu" zvanou .grad. 
    // Optimizer projde všechny své zaregistrované váhy a tyto kapsy vynuluje.
    // Děláme to proto, aby se nová chyba v tomto kroku nesčetla s chybou z minulé lekce.
    optimizer.zero_grad();

    // D. ZPĚTNÝ CHOD (VÝPOČET OPRAV - ZDE DOCHÁZÍ K ANALÝZE)
    // Příkaz loss.backward() spustí řetězovou reakci od konce k začátku.
    // Projde cestu, jakou vznikla chyba, a do každé váhy (do té "kapsy" .grad) 
    // zapíše hodnotu: "Jak moc a jakým směrem se má tato váha změnit".
    // POZOR: V tomto kroku se váha v paměti ještě fyzicky NEMĚNÍ! Pouze se plní kapsa .grad.
    loss.backward();

    // E. AKTUALIZACE PARAMETRŮ (FYZICKÁ ZMĚNA)
    // Optimizer nyní "obejde" všechny váhy, které má v seznamu. 
    // U každé se podívá do její kapsy .grad (kterou právě naplnil příkaz backward).
    // Vezme tam nalezené číslo, vynásobí ho learningRate a o tento kousek 
    // fyzicky přepíše hodnotu váhy v paměti.
    optimizer.step();

    Console.WriteLine($"Epocha: {epoch}, Aktuální chyba: {loss.item<float>():F8}");
    Console.WriteLine();
}

// --- 5. VÝSLEDEK ---
// Váha v paměti 'model.weight' je nyní díky 500 krokům optimizeru upravena na ideální hodnotu.
float finalWeight = model.weight.item<float>();
Console.WriteLine($"\nFinální naučená váha: {finalWeight:F4}");

// Test: Použijeme model s novou váhou na nové číslo.
var testInput = tensor(new float[] { 10 }, [1, 1]);
var result = model.forward(testInput);
Console.WriteLine($"Test pro 10: {result.item<float>():F2} (Očekáváno ~30)");
*/

