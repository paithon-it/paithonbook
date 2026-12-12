---
titolo_ricerca: "Pruning: togliere i pesi che non servono"
descrizione: "Che cos'è il pruning: quali pesi si tolgono, perché togliere il
  90% dei pesi non rende la rete più veloce e che cosa dà il biglietto
  vincente."
---
# Meno pesi: la promessa che si riscuote male

In una rete neurale si possono eliminare novanta pesi su cento, e la rete
continua a rispondere quasi come prima. Lo si verifica con un programma che
toglie i pesi a una piccola rete addestrata a riconoscere cifre scritte a mano,
e che ne stampa i risultati. Sulle reti grandi lo hanno mostrato Han e
colleghi, che hanno ridotto il numero dei parametri di nove volte su AlexNet e
di tredici su VGG-16 senza perdere accuratezza {cite}`han2015learning`.

L'operazione di togliere pesi a una rete si chiama **potatura** (*pruning*).
Fra le tre leve con cui si riduce un modello è quella che promette di più, ma
[in pratica mantiene meno di quanto promette]{.pt-matita}. Una rete da cui si è
tolto il novanta per cento dei pesi, infatti, non diventa più veloce nella
stessa proporzione, perché la moltiplicazione fra matrici che si esegue di
solito, detta densa, moltiplica anche gli zeri. Per guadagnare tempo bisogna
cambiare il modo di moltiplicare, e cambiarlo conviene solo a certe condizioni.

## Quali pesi si tolgono

Per potare una rete bisogna anzitutto decidere quali pesi togliere. Il criterio
che si usa quasi sempre è anche il più sbrigativo che ci sia, perché guarda
solo quanto è grande ciascun peso.

`````{tab} Elementare

Una squadra di calcio ha appena vinto il campionato, ma la società deve ridurre
le spese, e a giugno il presidente deve mandare via nove giocatori su dieci.
Chiunque mandi via, la squadra perderà qualcosa: si tratta solo di scegliere le
perdite che fanno meno danno. Nessuno, però, sa quanto valga davvero ciascun
giocatore, e allora il presidente guarda i minuti giocati durante il campionato
e manda via chi ne ha giocati meno.

In una rete neurale un numero simile ai minuti giocati c'è già, ed è il peso di
ciascun collegamento. Il peso dice quanto il collegamento conta, e un peso
vicino a zero cambia pochissimo il risultato: toglierlo sembra quindi innocuo.
Si ordinano allora tutti i pesi per grandezza, si tiene una percentuale dei più
grandi e gli altri si mettono a zero. È la **potatura per grandezza**
(*magnitude pruning*), un criterio che non guarda quale lavoro svolga ciascun
collegamento.

Guardando solo i minuti, il presidente fa quattro scommesse, e le perde tutte e
quattro. La prima scommessa è che la squadra fosse già sistemata al meglio,
così che nessun piccolo cambio di ruolo potesse migliorarla; a giugno, invece,
la squadra è come l'ha lasciata il campionato, a metà di un aggiustamento. La
seconda è che due giocatori con gli stessi minuti lascino lo stesso vuoto, ma
il portiere gioca quanto un difensore e non è altrettanto facile da sostituire.

La terza scommessa è che i vuoti si sommino. In realtà due giocatori che si
intendevano bene, mandati via insieme, lasciano un vuoto più grande della somma
dei due vuoti presi uno per uno. L'ultima è che il criterio, affidabile quando
si manda via un giocatore alla volta, resti valido anche quando se ne mandano
via nove su dieci in un pomeriggio. Eppure, con il ritiro estivo che viene
dopo, il criterio funziona lo stesso, e nessuno sa dire bene perché.

Se la squadra scendesse in campo subito dopo i tagli, senza allenarsi, il
risultato sarebbe un disastro. Nella rete, tolti nove pesi su dieci,
l'accuratezza passa dal novantotto al trentanove per cento: prima la rete
sbagliava una volta su cinquanta, adesso sbaglia tre volte su cinque.

[A salvare la squadra è il ritiro]{.pt-matita}. Dopo i tagli la rete si
addestra di nuovo, ma i tagli restano dove sono: i giocatori rimasti si
allenano nei ruoli lasciati vuoti, e dopo qualche settimana la squadra torna a
giocare bene. Chi è stato mandato via non rientra: dopo ogni seduta di
allenamento i pesi tagliati vengono rimessi a zero, così nessuno di loro può
riprendersi il posto.

Il ritiro funziona meglio se i tagli si fanno a scaglioni. Mandare via nove
giocatori su dieci in un pomeriggio e poi allenare quelli che restano dà un
risultato peggiore che mandarne via pochi, allenare la squadra, mandarne via
altri pochi, e così via. A ogni scaglione, infatti, si chiede alla squadra un
piccolo aggiustamento, che riesce a reggere.

Oltre un certo punto nemmeno il ritiro basta. Togliendo la metà dei pesi la
rete non perde niente; togliendone nove su dieci resta indietro di circa un
punto; togliendone diciannove su venti, di quasi cinque punti. Il ritiro
insegna ai giocatori rimasti a coprire i vuoti, ma non può far giocare in due
una partita per cui ne servono undici.

`````

`````{tab} Superiore

La **potatura per grandezza** (*magnitude pruning*) azzera i pesi il cui valore
assoluto è inferiore a una soglia, fissata di solito come un percentile dei
valori assoluti di ciascuna matrice. È il criterio adottato da Han e colleghi
{cite}`han2015learning`.

*Optimal Brain Damage* (OBD) {cite}`lecun1990optimal`, di venticinque anni
prima, è stato scritto proprio per superare questo criterio, non per
giustificarlo. Si propone infatti di «andare oltre l'approssimazione che
grandezza uguale importanza», e mostra sperimentalmente che ordinare i pesi
per grandezza peggiora l'obiettivo più che ordinarli per importanza stimata.
Ricostruire il criterio per grandezza dentro il quadro di OBD serve a vedere
quante approssimazioni nasconde. Consideriamo uno spostamento
$\delta\boldsymbol{\theta}$ dei pesi: sviluppata in serie di Taylor, la
variazione della perdita è

$$
\delta \mathcal{L} = \mathbf{g}^{\top}\delta\boldsymbol{\theta}
+ \tfrac{1}{2}\,\delta\boldsymbol{\theta}^{\top}\mathbf{H}\,\delta\boldsymbol{\theta}
+ O(\|\delta\boldsymbol{\theta}\|^3),
$$

dove $\mathbf{g}$ è il gradiente e $\mathbf{H}$ l’Hessiana. A partire da questo
sviluppo OBD introduce tre approssimazioni, e dà a ciascuna un nome.
L'approssimazione *quadratica* arresta lo sviluppo al secondo ordine. Quella
*estremale* suppone che si poti ad addestramento concluso, quando il gradiente
è nullo e il primo termine sparisce. Quella *diagonale*, infine, trascura i
termini fuori dalla diagonale dell'Hessiana, così il costo si scompone in un
addendo per ciascun peso, $\tfrac{1}{2}h_{ii}\,\delta \theta_i^2$.

Azzerare il peso $i$-esimo vuol dire porre $\delta\theta_i = -w_i$, dove $w_i$
è il valore di $\theta_i$ a fine addestramento, e comporta un costo $s_i =
\tfrac{1}{2}h_{ii}w_i^2$, che OBD chiama **salienza** (*saliency*). Le $h_{ii}$
si calcolano con una ricorsione simile alla retropropagazione, con lo stesso
costo del gradiente e senza mai costruire l’Hessiana intera. Se poi si
trascura il termine che contiene la derivata seconda dell’attivazione
(l’approssimazione di Levenberg-Marquardt), sono sempre positive. Si noti che
l’ordinamento per salienza non coincide ancora con quello per $|w_i|$:
coincide con esso sotto una quarta ipotesi, che OBD non introduce, cioè che la
diagonale sia uniforme, con gli elementi tutti uguali.

In definitiva le approssimazioni sono quattro, non una, e si sa che sono false
tutte e quattro: il costo non è quadratico, una rete al termine
dell’addestramento con Adam non si trova in un minimo, l’Hessiana non è
diagonale e la sua diagonale non è uniforme. Gli autori di OBD misurano fin
dove reggono le loro tre approssimazioni, e l’accordo con la previsione si
mantiene fino a circa il trenta per cento dei pesi tolti. Potare al novanta per
cento vuol dire quindi spingersi tre volte oltre quel limite. Eppure, se dopo
il taglio si riaddestra la rete, il criterio funziona lo stesso.

[Il taglio da solo non basta, perché la rete che resta non si trova più vicino
al minimo verso cui l'addestramento l'aveva portata]{.pt-matita}. In altri
termini, i pesi superstiti sono stati ottimizzati rispetto a una funzione che
comprendeva anche quelli azzerati. Il **riaddestramento con maschera fissa**
riporta i superstiti in un minimo della funzione ristretta: la maschera dei
pesi sopravvissuti si applica dopo ogni passo dell’ottimizzatore, così i pesi
tagliati restano sempre a zero.

Nella pratica il ciclo si ripete: si pota una frazione dei pesi, si riaddestra,
si pota di nuovo {cite}`han2015learning`. Lo faceva già OBD, che teneva fissi a
zero i parametri tolti, riaddestrava la rete e ripeteva la procedura. A parità
di accuratezza la **potatura iterativa** (*iterative pruning*) toglie più pesi
di quella eseguita in un colpo solo: su AlexNet, senza perdita di accuratezza,
riduce i parametri di nove volte invece che di cinque. La ragione è la stessa
che limita lo sviluppo di Taylor, valido per spostamenti piccoli: a ogni
passata si chiede alla rete un adattamento piccolo invece che uno enorme.

`````

Vediamo la potatura all'opera su una rete piccola e su pochi dati, così che il
programma resti corto e giri in mezzo minuto. Il compito è riconoscere cifre
scritte a mano: la rete riceve un'immagine di otto pixel per otto e deve dire
quale delle dieci cifre rappresenti. Per ciascuna frazione di pesi tolti il
programma riparte dalla rete intera, la pota e ne misura l'accuratezza subito
dopo il taglio e dopo il riaddestramento.

```python
import torch
from torch import nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

torch.manual_seed(0)
# un thread solo: due esecuzioni di fila danno lo stesso numero. Su un'altra
# macchina le ultime cifre ballano, perche' cambia l'ordine delle somme
torch.set_num_threads(1)

dati = load_digits()
Xtr, Xte, ytr, yte = train_test_split(dati.data / 16.0, dati.target,
                                      test_size=0.3, random_state=0)
Xtr = torch.tensor(Xtr, dtype=torch.float32)
Xte = torch.tensor(Xte, dtype=torch.float32)
ytr, yte = torch.tensor(ytr), torch.tensor(yte)


def costruisci(seme=0):
    torch.manual_seed(seme)
    return nn.Sequential(nn.Linear(64, 256), nn.ReLU(),
                         nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 10))


def addestra(rete, passi, maschere=None):
    """Se ci sono le maschere, i pesi tagliati vengono rimessi a zero
    dopo ogni passo: l'ottimizzatore non puo' farli risorgere."""
    opt = torch.optim.Adam(rete.parameters(), lr=1e-3)
    matrici = [p for p in rete.parameters() if p.dim() == 2]
    for _ in range(passi):
        nn.functional.cross_entropy(rete(Xtr), ytr).backward()
        opt.step()
        opt.zero_grad()
        if maschere:
            with torch.no_grad():
                for p, m in zip(matrici, maschere):
                    p *= m
    return rete


def accuratezza(rete):
    with torch.no_grad():
        return (rete(Xte).argmax(1) == yte).float().mean().item() * 100


rete = addestra(costruisci(), 600)
pieni = [p.detach().clone() for p in rete.parameters()]
print(f"rete intera: {accuratezza(rete):.1f}%")
print()
print(f"{'tolti':>7} {'subito dopo':>13} {'dopo il riaddestramento':>25}")
for frazione in (.5, .8, .9, .95):
    with torch.no_grad():
        for p, originale in zip(rete.parameters(), pieni):
            p.copy_(originale)                 # si riparte sempre dalla rete intera
        maschere = []
        for p in [q for q in rete.parameters() if q.dim() == 2]:
            soglia = p.abs().flatten().kthvalue(int(frazione * p.numel())).values
            m = (p.abs() >= soglia).float()
            p *= m
            maschere.append(m)
    subito = accuratezza(rete)
    dopo = accuratezza(addestra(rete, 300, maschere))
    print(f"{frazione*100:>6.0f}% {subito:>12.1f}% {dopo:>24.1f}%")

# il controllo: stessi trecento passi con un Adam nuovo, ma senza potare
with torch.no_grad():
    for p, originale in zip(rete.parameters(), pieni):
        p.copy_(originale)
print()
print(f"controllo, rete intera con altri 300 passi: "
      f"{accuratezza(addestra(rete, 300)):.1f}%")
```

```text
rete intera: 97.8%

  tolti   subito dopo   dopo il riaddestramento
    50%         95.9%                     98.0%
    80%         66.5%                     97.6%
    90%         39.3%                     96.9%
    95%         30.4%                     93.0%

controllo, rete intera con altri 300 passi: 98.0%
```

La colonna di mezzo e quella di destra dicono due cose diverse, e quella che
conta è la seconda. Subito dopo aver tolto nove pesi su dieci la rete
riconosce meno di due cifre su cinque, mentre dopo trecento passi di
riaddestramento è tornata a 96,9 contro il 97,8 di partenza. Ha perso quindi
circa un punto, pur avendo un decimo dei collegamenti.

Il decimale, però, va preso con cautela. Su un altro processore la stessa
esecuzione, con lo stesso seme, dà valori diversi di qualche decimo, perché la
macchina esegue le somme in un altro ordine: l’ultima cifra dei calcoli cambia,
e trecento passi di addestramento amplificano la differenza.

Con la metà dei pesi tolti l'accuratezza è perfino salita di due decimi, e si
sarebbe tentati di concluderne che potare migliori la rete. Il riaddestramento,
però, dà alla rete potata trecento passi in più e un ottimizzatore nuovo, che
la rete intera non riceve. Se gli stessi passi si danno alla rete intera, senza
potare niente, anche lei arriva al 98,0%, come mostra la riga del controllo. I
due decimi in più vengono quindi dal riavvio dell’ottimizzatore, non dalla
potatura.

Il programma pota in un colpo solo, per restare breve. Nella pratica
si pota in più passate: si toglie una parte dei pesi, si riaddestra, se ne
toglie un’altra parte, e così via. È quello che mostra la
{numref}`fig-potatura`, con tredici passate consecutive più lo stato di
partenza.

La figura è animata: nella versione online i pesi si spengono una passata dopo
l'altra e la curva si allunga da sinistra a destra. La rete della figura ha un
solo strato nascosto invece di due, quindi i suoi numeri non coincidono con
quelli della tabella, né devono coincidere: conta la forma della curva, non i
singoli valori.

```{figure} ../figures/potatura-che-assottiglia.svg
:name: fig-potatura
:alt: "Due riquadri affiancati. A sinistra una griglia di sedici per sedici quadratini, un campione dei pesi del primo strato di una rete: all'inizio sono tutti pieni, e passata dopo passata se ne svuotano sempre di più, fino a restare vuota o quasi. A destra la curva dell'accuratezza contro la frazione di pesi tolti, tracciata un punto per passata: resta piatta poco sotto il cento per cento mentre si tolgono i primi nove pesi su dieci, e poi precipita nelle ultime passate. Sotto, a ogni passata, quanti pesi sono stati tolti e l'accuratezza corrispondente."
:width: 100%

Tredici passate di potatura iterativa su una rete piccola, più lo stato di
partenza. A sinistra i pesi che restano, a destra la perdita di accuratezza che
ne segue. La curva non scende gradualmente: resta piatta finché si tolgono i
primi nove pesi su dieci, e poi cade. Il punto in cui cade non si conosce in
anticipo, e per questo si pota misurando l’accuratezza a ogni passata, invece
di scegliere una percentuale all’inizio.
```

## Perché la moltiplicazione non si accorge degli zeri

Una matrice con molti elementi nulli si dice **sparsa** (*sparse*), per
distinguerla da una matrice piena. Il calcolatore, però, moltiplica una matrice
sparsa esattamente come una piena, anche quando gli zeri sono il novantacinque
per cento degli elementi.

```python
torch.manual_seed(0)
# nomi tutti nuovi: nel notebook compagno le pagine si susseguono nello stesso
# spazio dei nomi, e riusare `W` costringerebbe a rieseguirle sempre in ordine
piena = torch.randn(1024, 1024)
soglia = piena.abs().flatten().kthvalue(int(0.95 * piena.numel())).values
sparsa = piena * (piena.abs() >= soglia)
ingressi = torch.randn(1024, 256)

zeri = (sparsa == 0).float().mean().item()
fatte = piena.numel() * ingressi.shape[1]
print(f"zeri nella matrice sparsa: {zeri * 100:.0f}%")
print(f"moltiplicazioni che servirebbero: una su {1 / (1 - zeri):.0f}")
print(f"moltiplicazioni che il calcolatore fa, in tutti e due i casi: "
      f"{fatte / 1e6:.0f} milioni")
print(f"  di cui per zero: {fatte * zeri / 1e6:.0f} milioni")
```

```text
zeri nella matrice sparsa: 95%
moltiplicazioni che servirebbero: una su 20
moltiplicazioni che il calcolatore fa, in tutti e due i casi: 268 milioni
  di cui per zero: 255 milioni
```

[Il lavoro utile è venti volte minore, ma il lavoro risparmiato è
zero]{.pt-matita}: il calcolatore esegue gli stessi duecentosessantotto milioni
di moltiplicazioni in tutti e due i casi, e duecentocinquantacinque milioni di
queste, il novantacinque per cento, sono moltiplicazioni per zero.

Un cronometro conferma il conteggio: il prodotto con la matrice sparsa non è
venti volte più veloce, ma impiega lo stesso tempo. Il programma stampa però il
conteggio e non il tempo, perché il cronometro dipende dalla macchina e da
quanto è occupata, mentre il conteggio delle moltiplicazioni non ne dipende.

`````{tab} Elementare

Quando moltiplica due matrici, un calcolatore non guarda i numeri: esegue
sempre la stessa identica sequenza di operazioni, qualunque valore abbiano, e
moltiplicare per zero gli costa quanto moltiplicare per qualunque altro numero.

Per guadagnare tempo bisognerebbe saltare gli zeri, e per saltarli bisogna
sapere dove sono: si tiene allora in memoria l’elenco delle posizioni dei soli
numeri diversi da zero. Quell'elenco, però, occupa a sua volta spazio e va
letto anche lui, e i salti fanno perdere tempo, perché rompono l’ordine
regolare con cui i numeri arrivano dalla memoria.

Saltare gli zeri, allora, a volte conviene e a volte no, e dipende da due cose:
da quanto è vuota la matrice e da quale macchina la moltiplica. Su un
processore normale, con novantacinque zeri su cento, l’elenco conviene e il
guadagno è reale; con metà degli elementi a zero non conviene, perché tenere
traccia delle posizioni costa più tempo di quanto ne faccia risparmiare. Su una
scheda grafica non conviene quasi mai: lì la moltiplicazione ordinata è così
veloce che saltare gli zeri è più lento che moltiplicarli.

Per questo si sente dire spesso che la potatura non fa guadagnare tempo, e
l'affermazione è vera proprio dove i modelli grandi vengono eseguiti, cioè
sulle schede grafiche.

Lo spazio, invece, si riduce davvero, purché gli zeri siano tanti. Per non
scrivere gli zeri, infatti, bisogna annotare accanto a ogni numero conservato
l’indirizzo della sua casella, che occupa più o meno quanto il numero stesso:
con novanta zeri su cento la matrice si salva in circa un quinto dello spazio,
mentre con metà zeri non si risparmia niente. Per chi deve distribuire un
modello questo conta, ma lo spazio su disco e la velocità di risposta sono due
cose diverse.

Per guadagnare anche in velocità si tolgono i pesi **a blocchi** invece che uno
per uno: non il singolo collegamento più debole, ma un neurone intero con tutti
i collegamenti che vi arrivano, cioè una riga intera della griglia dei pesi.
Una rete a cui si toglie un neurone intero è a tutti gli effetti una rete più
piccola, perché la sua griglia ha una riga in meno, e moltiplicare una griglia
più piccola richiede meno lavoro, senza bisogno di accorgimenti. Lo svantaggio
è una perdita di accuratezza: scegliendo a blocchi si è costretti a eliminare
anche i pesi utili che si trovavano nella riga sbagliata.

Esiste anche una via di mezzo, che toglie i pesi a gruppi molto piccoli invece
che a righe intere. A sceglierla non è chi addestra la rete, ma chi progetta le
macchine. Certe schede grafiche, infatti, sanno saltare gli zeri a una
condizione: che gli zeri stiano nei posti previsti. In ogni gruppo di quattro
pesi consecutivi almeno due devono essere zero, sempre e in tutta la griglia.

Con questa regola la moltiplicazione resta abbastanza ordinata da essere
veloce, e chi toglie i pesi resta abbastanza libero da non dover eliminare
righe intere. Il vincolo, però, non ammette eccezioni: dove in un gruppo ci
sono tre pesi utili consecutivi, uno dei tre va a zero lo stesso.

`````

`````{tab} Superiore

Un kernel GEMM esegue il prodotto matriciale denso operando su tessere
regolari, con accessi alla memoria contigui e prevedibili. È il regime per cui
l’hardware è costruito, e la {doc}`sezione su GEMM e tensor
core </GPU/gemm-e-tensor-core>` spiega perché uscirne sia costoso. La sparsità
non strutturata distrugge proprio le due proprietà che rendono veloce quel
kernel: la regolarità dell’accesso e la possibilità di riempire le unità
vettoriali.

Passare a un **formato sparso** (CSR e simili, cioè la matrice scritta come
l'elenco delle sole posizioni non nulle, riga per riga) vuol dire quindi
cambiare kernel, non adattare quello di prima. Se il cambio convenga, lo
stabiliscono soltanto le misure.

Ad esempio, nel prodotto di una matrice sparsa di $1024 \times 1024$ per un
blocco di 256 colonne, su CPU e misurando il tempo di processore, il formato
CSR eguaglia il prodotto denso intorno al venti per cento di densità. Al cinque
per cento di densità, che è il caso della matrice del programma, con
novantacinque zeri su cento, il CSR è dalle cinque alle sette volte più veloce,
a seconda della macchina.

Su GPU la soglia di pareggio scende molto più in basso, perché il kernel denso
lavora vicino al picco e gli accessi irregolari costano di più; per questo, in
pratica, la sparsità non strutturata si usa poco. Il limite è imposto
dall’hardware, non dall’aritmetica.

Ne segue una distinzione operativa fra i tipi di sparsità:

- la **sparsità non strutturata** (*unstructured sparsity*) riduce i parametri
  ma non il tempo del kernel denso, che è quello eseguito da quasi tutti.
  Serve a ridurre la dimensione del file, se la densità è abbastanza bassa da
  compensare il costo degli indici (in CSR, con valori e indici a 32 bit, un
  elemento non nullo occupa il doppio di uno denso, e il pareggio cade al
  cinquanta per cento di densità). Serve anche come strumento di indagine, ad
  esempio nello studio dell’ipotesi del biglietto vincente;
- la **sparsità strutturata** (*structured sparsity*) rimuove unità intere
  (righe e colonne di una matrice, canali di una convoluzione, teste di
  attenzione {cite}`michel2019sixteen,voita2019analyzing`, strati). Il
  risultato è un tensore più piccolo e denso, su cui si esegue lo stesso kernel
  di prima: il guadagno è reale e proporzionale alla riduzione. Lo svantaggio è
  che il vincolo strutturale esclude molte configurazioni buone, e a parità di
  parametri rimossi l’accuratezza è peggiore;
- esiste infine una via di mezzo, imposta dall’hardware: alcuni acceleratori
  sono progettati per schemi **a densità fissa locale** (ad esempio due valori
  non nulli ogni quattro consecutivi), abbastanza regolari da essere eseguiti
  velocemente e abbastanza liberi da non ridursi a una potatura a blocchi. È un
  compromesso deciso da chi progetta i chip, non da chi addestra.

`````

### Due su quattro

Gli schemi a densità fissa sono quelli con lo stesso numero massimo di pesi non
nulli in ogni gruppo. Il più diffuso è lo schema **2:4**: in ogni gruppo di
quattro pesi consecutivi, almeno due sono zero. Lo schema è così regolare che
i tensor core della {doc}`sezione su GEMM e tensor
core </GPU/gemm-e-tensor-core>` lo eseguono con pochi circuiti aggiuntivi, e
lascia comunque alla potatura la scelta, dentro ogni gruppo, dei pesi da
tenere.

`````{tab} Elementare

La griglia dei pesi si divide, riga per riga, in gruppetti di quattro caselle.
La regola è una sola e vale in tutta la griglia: in ogni gruppetto restano al
più due numeri, di solito i due più grandi, e gli altri diventano zero. La
griglia così potata si scrive in poco più della metà dello spazio, perché di
ogni gruppetto si tengono solo i due numeri rimasti, ciascuno con una piccola
etichetta che dice in quale delle quattro caselle si trovava. All'etichetta
bastano due cifre binarie, perché le caselle sono quattro.

Al momento di moltiplicare, il chip legge di ogni gruppetto i due numeri
rimasti e le loro etichette, e fra i numeri d'ingresso prende soltanto i due
che vanno moltiplicati proprio con quelle caselle. Non tocca gli altri due,
perché andrebbero moltiplicati per zero. In ogni gruppetto le moltiplicazioni
sono quindi due invece di quattro, cioè metà del lavoro. [Siccome la regola è
la stessa per tutti i gruppetti, ogni parte del chip ha esattamente lo stesso
lavoro delle altre]{.pt-matita}, e nessuna resta ad aspettare.

Lo svantaggio è il vincolo: un gruppetto con tre pesi utili ne perde uno, e la
rete ne risente. Per questo, dopo aver azzerato i pesi, la rete si addestra di
nuovo, per tutto il tempo che era servito la prima volta, e i pesi rimasti
imparano a compensare quelli tolti: così la rete torna quasi all’accuratezza di
prima.

Con i modelli linguistici grandi, però, ripetere l'addestramento costerebbe
troppo, e si pota senza rifarlo. In questo caso la regola dei due su quattro fa
perdere più punti che togliere la stessa metà dei pesi dove si vuole, e un
breve riaddestramento recupera buona parte della differenza, senza colmarla.

Inoltre la velocità doppia vale solo per le moltiplicazioni. I numeri da
portare dalla memoria, infatti, non si dimezzano, e l'intero calcolo accelera
meno di due volte: in un modello grande, le moltiplicazioni di uno strato
diventano una volta e mezza più veloci, e la risposta intera diventa più veloce
di un quarto.

`````

`````{tab} Superiore

Lo schema delle Sparse Tensor Core di NVIDIA {cite}`mishra2021accelerating`
impone che, in ogni gruppo di quattro pesi consecutivi lungo la dimensione di
riduzione, almeno due siano nulli. Una matrice $R \times C$ si memorizza in
forma compressa come $R \times C/2$ valori e, per ciascuno, un indice di 2 bit
che ne indica la posizione nel gruppo. Il sovraccarico dei metadati è quindi
del 12,5% sui valori a 16 bit e del 25% su quelli a 8. Il tensor core usa gli
indici per prelevare dall'altra matrice i soli due elementi corrispondenti di
ogni gruppo, ed esegue metà delle moltiplicazioni: il suo picco aritmetico è
perciò il doppio di quello denso.

L'accelerazione di un GEMM intero, però, resta sotto il doppio e dipende dalla
forma delle matrici e dall'intensità aritmetica, perché si dimezzano i prodotti
ma non i byte da trasferire, e i pesi compressi con i loro indici occupano più
della metà dello spazio. Wanda è un metodo di potatura per i modelli
linguistici grandi. Nelle misure del lavoro che lo presenta, fatte su una A6000
e simulate con i kernel GEMM di CUTLASS, i prodotti degli strati lineari di
LLaMA-65B a batch 1 diventano da 1,54 a 1,63 volte più veloci, mentre
l’inferenza completa di LLaMA-7B diventa 1,24 volte più veloce
{cite}`sun2024simple`.

[Poiché il vincolo è locale e uniforme, conserva le due proprietà che la
sparsità non strutturata distrugge]{.pt-matita}, la regolarità dell'accesso e
il riempimento delle unità di calcolo, e in più bilancia il carico per
costruzione.

La procedura proposta dagli autori dello schema consiste nell'addestrare il
modello denso, potarlo a 2:4 per modulo (in ogni gruppo si tengono i due pesi
più grandi) e riaddestrarlo con lo stesso ottimizzatore, lo stesso schedule
del tasso di apprendimento e lo stesso numero di epoche, cioè con un secondo
addestramento intero. Su un'ampia gamma di reti di visione e di linguaggio
questa procedura recupera l'accuratezza del modello denso, con eccezioni che
gli autori stessi segnalano: le reti già snelle, come MobileNet, richiedono
prima una permutazione dei canali, e alcune reti generative non la recuperano
del tutto.

Sui modelli linguistici grandi, dove un secondo addestramento costa troppo, si
pota dopo l'addestramento. Wanda {cite}`sun2024simple` toglie i pesi con il
prodotto $|W_{ij}|\,\lVert\mathbf{X}_j\rVert_2$ più piccolo, un prodotto che
tiene conto sia della grandezza del peso sia della norma della componente
d'ingresso per cui il peso viene moltiplicato, e non aggiorna gli altri pesi.
SparseGPT {cite}`frantar2023sparsegpt`, al contrario, aggiorna i superstiti
strato per strato con la stessa ricostruzione del secondo ordine usata da GPTQ.

Il lavoro su Wanda misura su LLaMA e LLaMA-2 l'accuratezza media in sette
compiti affrontati senza esempi (*zero-shot*). Nelle sue tabelle, con il
vincolo 2:4 l'accuratezza scende di qualche punto in più che con il 50% di
sparsità libera, sia con Wanda sia con SparseGPT, perché il vincolo esclude
configurazioni buone. Un breve
fine-tuning con LoRA recupera buona parte della differenza, ma non colma il
divario con il 50% libero sottoposto allo stesso fine-tuning.

`````

### Un chip che guarda i numeri

La via di mezzo a densità fissa è un compromesso pensato per l’hardware che
moltiplica matrici piene. Un acceleratore costruito solo per far rispondere un
modello già addestrato può spingersi oltre, e saltare gli zeri ovunque si
trovino: nei pesi, che la potatura ha azzerato, e negli ingressi di ogni
strato. Dopo una ReLU, la funzione che lascia passare i valori positivi e
azzera quelli negativi, gli ingressi sono infatti spesso nulli per metà o più.

Fra gli acceleratori di questo tipo, EIE di Han e colleghi {cite}`han2016eie`
salta gli zeri nel prodotto fra una matrice di pesi e un vettore, mentre SCNN
di Parashar e colleghi {cite}`parashar2017scnn` fa lo stesso per le
convoluzioni, lo strato delle reti per immagini descritto per esteso nella
{doc}`sezione sulle reti convoluzionali </DeepLearning/reti-convoluzionali>`.

`````{tab} Elementare

Il calcolatore che moltiplica griglie piene non guarda i numeri, e anche quello
dei due su quattro guarda solo le etichette. Un chip costruito apposta, come
EIE, li guarda. Prima di cominciare riscrive la griglia dei pesi colonna per
colonna, tenendo solo i numeri diversi da zero, ciascuno con un'etichetta che
dice quante caselle vuote lo precedono. Ad esempio, una colonna con un 3 nella
seconda casella e un 5 nella settima diventa «una vuota, poi 3; quattro vuote,
poi 5».

L'etichetta è corta: quattro cifre binarie, cioè sedici combinazioni, da zero a
quindici. Se le caselle vuote consecutive sono di più, si scrive uno zero finto
che fa da segnaposto, e si ricomincia a contare. Nemmeno i pesi sono scritti
per intero: la rete ne usa soltanto sedici valori diversi, raccolti in una
tavola comune a tutta la griglia, e al posto di ciascun peso c'è la sua
posizione nella tavola, scritta con altre quattro cifre binarie.

Poi arriva la fila di numeri da moltiplicare per la griglia, il *vettore*
d'ingresso. I suoi zeri non vengono nemmeno inviati, mentre ogni numero diverso
da zero va contemporaneamente a tutti i banchi del chip. I banchi sono i
piccoli moltiplicatori di cui il chip è fatto, e ciascuno tiene una parte delle
righe della griglia; ogni banco moltiplica il numero ricevuto soltanto per i
pesi non nulli della colonna corrispondente. In questo modo un prodotto per
zero non si calcola mai, tranne quelli con gli zeri finti dei segnaposto.

Tutte queste etichette, però, hanno un costo: occupano memoria e vanno lette
anche loro, così il risparmio reale resta molto sotto quello che prometterebbe
il conteggio delle sole moltiplicazioni. Inoltre i banchi non finiscono tutti
insieme, perché a uno toccano più pesi non nulli che a un altro, e il banco in
anticipo resterebbe ad aspettare gli altri se una coda di lavoro non lo tenesse
occupato.

Per le reti che analizzano immagini esiste una variante, SCNN. In queste reti
ogni peso incontra quasi ogni numero dell'ingresso, e allora il chip moltiplica
a blocchi tutte le coppie di numeri non nulli, poi invia ciascun prodotto nella
casella giusta del risultato. Lo smistamento diventa così la parte costosa: due
prodotti destinati alla stessa casella nello stesso istante devono fare la
fila, e per ridurre gli ingorghi le caselle si raddoppiano.

[Il bilancio si rovescia quando gli zeri sono pochi]{.pt-matita}, come davanti
a un'immagine quasi piena: lo smistamento costa allora più di quanto faccia
risparmiare, e un chip che moltiplica tutto è più veloce. Il guadagno si
riduce anche nel caso opposto, quando i pesi non nulli sono troppo pochi per
riempire un blocco, perché una parte dei moltiplicatori resta senza lavoro.

`````

`````{tab} Superiore

EIE {cite}`han2016eie` calcola $\mathbf{o} = \mathbf{W}\mathbf{a}$, il prodotto
fra la matrice dei pesi e il vettore delle attivazioni d'ingresso, per uno
strato completamente connesso potato. I pesi sono memorizzati in formato per
colonne (CSC): per ogni colonna $\mathbf{W}_{:,j}$ ci sono un vettore dei
valori non nulli e un vettore di indici relativi a 4 bit, ciascuno dei quali
conta gli zeri che precedono la voce corrispondente; dopo quindici zeri
consecutivi si inserisce uno zero esplicito. Il valore stesso, a sua volta, è
un indice a 4 bit in un dizionario di sedici pesi condivisi.

Le attivazioni restano in formato denso. Una rete di rilevamento degli elementi
non nulli (*leading non-zero detection*) individua gli $a_j \neq 0$ e li
trasmette in broadcast ai 64 elementi di calcolo, a cui le righe di
$\mathbf{W}$ sono assegnate a turno (la riga $i$ all'elemento $i \bmod 64$);
ciascun elemento scorre la propria parte della colonna $j$ e accumula i
prodotti. Il lavoro è quindi proporzionale al numero di pesi non nulli nelle
colonne con $a_j \neq 0$, invece che alle dimensioni dell'intera matrice: ad
esempio, con pesi al 10% e attivazioni al 30% di densità, si eseguono circa tre
moltiplicazioni su cento.

I costi sono gli indici e lo sbilanciamento del carico. Gli autori citano gli
indici, insieme alla tecnologia a 45 nm di EIE contro i 28 nm delle GPU di
confronto, fra le ragioni per cui il risparmio energetico reale resta circa
dieci volte sotto quello teorico. Lo sbilanciamento del carico fra gli elementi
di calcolo è assorbito da code di profondità otto.

SCNN {cite}`parashar2017scnn` estende l'idea alle convoluzioni, comprimendo sia
i pesi sia le attivazioni. Il suo flusso di dati, detto *planar-tiled,
input-stationary, Cartesian product*, sfrutta il fatto che, a passo unitario,
ogni peso di un filtro si moltiplica per ogni attivazione di una tessera del
piano d'ingresso; i valori delle tessere vicine che servono ai bordi vengono
scambiati a parte.

Ogni elemento di calcolo prende quindi un vettore di $F = 4$ pesi non nulli e
uno di $I = 4$ attivazioni non nulle, ne calcola tutti i sedici prodotti e li
smista, attraverso una crossbar, verso banchi di accumulatori scelti in base
alle coordinate d'uscita, che si ricavano dagli indici dei due fattori. I
banchi sono il doppio dei prodotti ($A = 2FI$), in modo da contenere le
collisioni.

Il limite di SCNN è la densità. A parità di moltiplicatori con un acceleratore
denso, e con più area dedicata a crossbar e accumulatori, [SCNN è più veloce
solo quando pesi e attivazioni hanno ciascuno una densità inferiore all’85%
circa]{.pt-matita}. È più efficiente in energia sotto l’83% rispetto a un
acceleratore denso semplice, e sotto il 60% rispetto a uno che già spegne le
moltiplicazioni per zero e comprime il traffico verso la memoria. Rende poco
anche quando i fattori non nulli sono troppo pochi per riempire l'array $4
\times 4$, come nei filtri $1 \times 1$, e sugli strati d'ingresso, che sono
densi al 100%.

`````

Proviamo allora a scrivere una matrice potata al 90% nel formato per colonne,
con gli indici a 4 bit, a moltiplicarla saltando gli zeri per un vettore uscito
da una ReLU, e a contare le operazioni eseguite.

```python
import numpy as np

rng = np.random.default_rng(0)
n = 512
W = rng.normal(size=(n, n)) * (rng.random((n, n)) < 0.1)   # potata: nove pesi su dieci a zero
a = np.maximum(rng.normal(size=n), 0)                      # dopo una ReLU: circa metà a zero

# per ogni colonna i soli pesi non nulli, ciascuno con quante righe vuote lo
# precedono scritto in 4 bit: più di 15 righe vuote di fila vogliono uno zero di riempimento
colonne = []
for j in range(n):
    voci, ultima = [], -1
    for i in np.flatnonzero(W[:, j]):
        while i - ultima > 16:
            ultima += 16
            voci.append((ultima, 0.0))
        voci.append((i, W[i, j]))
        ultima = i
    colonne.append(voci)

o, moltiplicazioni, a_vuoto = np.zeros(n), 0, 0
for j in np.flatnonzero(a):                  # gli zeri dell'ingresso non partono nemmeno
    for i, w in colonne[j]:
        o[i] += w * a[j]
        moltiplicazioni += 1
        a_vuoto += w == 0                    # un riempimento si moltiplica come gli altri
print("uguale al prodotto denso:", np.allclose(o, W @ a))
print(f"pesi nulli: {np.mean(W == 0):.0%}, ingressi nulli: {np.mean(a == 0):.0%}")
print(f"moltiplicazioni: {n * n} nel prodotto denso, {moltiplicazioni} saltando gli zeri"
      f" ({moltiplicazioni / (n * n):.1%}), {a_vuoto} delle quali sugli zeri di riempimento")
voci = sum(len(c) for c in colonne)
riempimento = sum(1 for c in colonne for _, w in c if w == 0)
print(f"voci del formato compresso: {voci}, di cui {riempimento} zeri di riempimento")
```

```text
uguale al prodotto denso: True
pesi nulli: 90%, ingressi nulli: 49%
moltiplicazioni: 262144 nel prodotto denso, 16407 saltando gli zeri (6.3%), 3009 delle quali sugli zeri di riempimento
voci del formato compresso: 31964, di cui 5797 zeri di riempimento
```

Con il 6,3% delle moltiplicazioni si ottiene lo stesso risultato del prodotto
denso. Un peso non nullo su dieci e un ingresso non nullo su due farebbero
sperare nel 5%: la differenza è dovuta agli zeri di riempimento, che si
moltiplicano come gli altri. Sono quasi seimila voci su trentaduemila, e
rappresentano il costo degli indici corti, in memoria e in calcoli.

### Spegnere invece di saltare

Saltare gli zeri fa risparmiare insieme tempo ed energia, ma richiede indici,
code e smistamento. Una strada meno costosa rinuncia al guadagno di tempo e
conserva quello di energia: il ciclo passa comunque, ma la parte di circuito
che non ha niente da fare resta ferma.

La tecnica si chiama **gating** (da *gate*, cancello: se ne chiude uno davanti
a una parte del circuito), e ha tre gradi: fermare i dati che entrano in un
moltiplicatore quando uno dei due numeri da moltiplicare è zero (*data
gating*), fermare il clock di un blocco inattivo (*clock gating*), oppure
staccare al blocco l’alimentazione (*power gating*).

Quanto rende ciascun grado dipende da come un circuito digitale consuma
energia: una parte la consuma ogni volta che un filo cambia valore, un’altra la
consuma sempre, anche a circuito fermo. La stessa scomposizione del consumo
spiega il *power wall* del {doc}`capitolo sulle GPU </GPU/overview>`.

`````{tab} Elementare

Dentro un chip quasi tutta l’energia si consuma quando un filo cambia valore.
Ogni filo è come un secchiello: per passare da zero a uno va riempito d’acqua
fino all’orlo, e per tornare a zero si svuota, perdendo quell’acqua. Un
secchiello più grande vuole più acqua; alzare l’orlo conta due volte, perché
l’acqua da versare è di più e bisogna portarla più in alto: con l’orlo alto il
doppio, la fatica è quattro volte tanto.

Il metronomo del chip batte il tempo, e a ogni battito si riempiono i
secchielli dei fili che cambiano valore, e solo quelli: un filo che resta
com’era non consuma niente. Più battiti al secondo vogliono dire più secchielli
da riempire. C’è poi un’acqua che si perde sempre, anche a chip fermo, perché i
rubinetti gocciolano: questa perdita si chiama **dispersione** (*leakage*).

A un banco, uno dei piccoli moltiplicatori del chip, arriva uno zero. Il
risultato è già noto, perché zero per qualunque peso fa zero, e al totale non
si aggiunge niente. Il banco allora non tira fuori il peso dal cassetto e non
tocca la calcolatrice: i suoi fili restano come stavano e nessun secchiello si
riempie. Su un chip per le reti che analizzano immagini, ad esempio, questo
solo accorgimento ha tolto quasi metà dell’energia consumata nei banchi.

[Il battito, però, passa lo stesso, e il banco lo trascorre fermo: si risparmia
acqua, non tempo]{.pt-matita}. Per risparmiare anche il battito bisogna sapere
in anticipo dove si trovano gli zeri, e a questo servono le etichette di EIE.

Un banco che per un intero strato non ha niente da fare si tappa le orecchie e
smette di sentire il metronomo. Nel banco non si muove più niente, nemmeno i
fili che portano il battito, che cambiano valore a ogni battito senza eccezioni
e sono fra quelli che consumano di più nel chip. Anche questo ha un costo: il
battito raggiunge il banco passando per un cancello in più, che lo ritarda
rispetto agli altri banchi, e chi progetta il chip deve rimettere tutti a
tempo. Con le orecchie tappate, però, i rubinetti del banco continuano a
gocciolare.

Per fermare anche le gocce si chiude la valvola del banco, e chiuderla ha tre
costi. Anzitutto il contenuto del tavolo del banco si perde, a meno di metterlo
prima in un cassetto che resta collegato. Riaprire, poi, vuol dire riempire di
nuovo i secchielli del banco, cioè consumare acqua, e aspettare un po’ prima di
ripartire. Infine, se tutti i banchi riaprissero insieme la pressione calerebbe
per tutti, e per questo le valvole si riaprono una alla volta.

Chiudere la valvola, quindi, conviene solo se la pausa è lunga. Se il banco
perde una goccia a ogni battito e riaprire costa quanto trenta gocce, chiudere
per una pausa di meno di trenta battiti costa più di quanto faccia risparmiare.
Per questo i due accorgimenti si usano insieme: le orecchie tappate per le
pause brevi, perché il banco non perde il contenuto del tavolo e riparte
subito, e la valvola chiusa per quelle lunghe.

Nessuno sa in anticipo quanto durerà una pausa, e per questo la regola pratica
è aspettare qualche battito prima di chiudere. Se le pause sono di due specie,
tante brevissime e poche lunghe, un banco fermo da quindici battiti si trova
molto probabilmente in una pausa lunga, e chiuderlo conviene.

Se invece a ogni battito il lavoro ha la stessa probabilità di tornare,
aspettare non dà nessuna informazione. È come tirare un dado a ogni battito e
far tornare il lavoro quando esce il sei: dopo dieci tiri senza sei, il sei non
è più vicino di prima, perché il dado non ricorda i tiri passati. Una pausa che
dura da quindici battiti ha quindi davanti a sé, in media, la stessa durata di
una appena cominciata, e allora o conviene chiudere subito, o non conviene mai.

`````

`````{tab} Superiore

La potenza media assorbita da un circuito CMOS si scompone nella somma seguente
{cite}`chandrakasan1994low`:

$$
P = p_{01}\, C_L\, V_{dd}^2\, f_{clk} + I_{sc}\, V_{dd} + I_{leak}\, V_{dd},
$$

dove $C_L$ è la capacità caricata, $V_{dd}$ la tensione di alimentazione,
$f_{clk}$ la frequenza del clock e $p_{01}$ il **fattore di attività**
(*activity factor*, in letteratura spesso $\alpha$), cioè la probabilità che il
nodo compia in un ciclo una transizione $0 \to 1$. Ciascuna di queste
transizioni preleva $C_L V_{dd}^2$ dall’alimentazione quando l’escursione del
nodo è piena, pari a $V_{dd}$, come nella logica CMOS ordinaria. $I_{sc}$ è la
corrente di cortocircuito, che scorre solo durante le commutazioni, quando i
due transistor del nodo conducono insieme: segue quindi l’attività come il
primo termine, di cui di norma è una piccola frazione. $I_{leak}$ è la corrente
di dispersione, che scorre anche a circuito fermo. Le correnti statiche dei
circuiti polarizzati, assenti nella logica CMOS ordinaria, si trascurano.

Lo scaling di Dennard riduceva $C_L$ e $V_{dd}$ a ogni generazione tecnologica,
e permetteva così di aumentare $f_{clk}$ a densità di potenza costante. Il
*power wall* è arrivato quando $V_{dd}$ ha smesso di scendere.

**Data gating.** Se un operando è zero il prodotto è noto, quindi non serve
propagare niente. Eyeriss {cite}`chen2017eyeriss`, l’acceleratore con flusso
*row stationary* descritto nella {doc}`sezione sulle reti
convoluzionali </DeepLearning/reti-convoluzionali>`, tiene ad esempio in ogni
elemento di calcolo uno *zero buffer* di 12 bit con le posizioni degli zeri fra
le attivazioni d’ingresso. Quando arriva uno zero, la logica di gating
disabilita la lettura del peso dalla memoria locale e impedisce al datapath
della moltiplicazione-accumulo di commutare: in altri termini, azzera il
$p_{01}$ di quella parte di circuito per quel ciclo.

Rispetto allo stesso elemento senza gating la potenza scende del 45%, e su
AlexNet la potenza del chip cala strato dopo strato, man mano che le
attivazioni si riempiono di zeri. [Il ciclo, però, passa lo stesso, e il
throughput non cambia]{.pt-matita}: per recuperarlo bisogna sapere in anticipo
dove si trovano gli elementi non nulli, cioè usare i formati compressi di EIE e
SCNN, con il loro costo in indici.

**Clock gating.** Il clock di un blocco passa per una porta comandata da un
segnale di abilitazione. Quando il blocco è disabilitato i registri non
caricano nuovi valori, la logica a valle vede ingressi fermi e si ferma anche
il ramo dell’albero di clock, che commuta a ogni ciclo ($p_{01} = 1$) e ha una
capacità elevata.

In questo modo il clock gating elimina il termine dinamico del blocco, ma non
la dispersione, e complica il progetto dell’albero di clock, dove la porta
aggiunge ritardo e sfasamento (*skew*) fra i rami {cite}`chandrakasan1994low`.
Eyeriss spegne così, strato per strato, gli elementi che la mappatura lascia
senza lavoro; nella ripartizione della potenza del chip, la rete del clock è,
insieme alle memorie locali, fra le voci dominanti.

**Power gating.** Un transistor di sospensione, un PMOS verso l’alimentazione
(*header*) o un NMOS verso massa (*footer*), isola il blocco su
un’alimentazione virtuale, e la dispersione del blocco crolla. Gli svantaggi
sono tre: lo stato si perde, salvo conservarlo in registri di ritenzione
alimentati a parte; il risveglio costa tempo ed energia, perché le capacità del
blocco vanno ricaricate; infine, chiudere tutti gli interruttori insieme
richiama una corrente di spunto (*in-rush*) che disturba l’alimentazione, e per
questo gli interruttori si chiudono in sequenza.

Le due tecniche, quindi, si usano insieme: il clock gating, che non perde lo
stato e riparte subito, sulle pause brevi, e il power gating su quelle lunghe.

La soglia fra pause brevi e pause lunghe si ricava da un bilancio di energia.
Sia $E_{ov}$ l’energia di uno spegnimento con il relativo risveglio, e sia
$E_{leak} = I_{leak}V_{dd}/f_{clk}$ l’energia dispersa in un ciclo. Staccare il
blocco per una pausa di $D$ cicli rende $E_{leak}\,D - E_{ov}$, una quantità
positiva solo sopra il punto di pareggio $D^* = E_{ov}/E_{leak}$.

Questo bilancio è un modello lineare; Hu e colleghi ricavano il pareggio da un
modello fisico della scarica dell’alimentazione virtuale, più fine di questa
semplice divisione, e lo usano per confrontare le politiche che decidono quando
staccare il blocco {cite}`hu2004microarchitectural`. La politica a tempo, che
stacca il blocco dopo $\tau$ cicli di inattività, tiene spente le unità in
virgola mobile di un processore superscalare fuori ordine fino al 28% dei
cicli, perdendo il 2% delle prestazioni nei risvegli.

Quanto aspettare prima di staccare, cioè quale $\tau$ scegliere, si ricava
dallo stesso bilancio. Arrivati a $\tau$ cicli di pausa, staccare il blocco
rende in media $E_{leak}\,\mathbb{E}[D - \tau \mid D > \tau] - E_{ov}$, e
quindi conviene se la **vita residua media** (*mean residual life*)
$\mathbb{E}[D - \tau \mid D > \tau]$ supera $D^*$. Se la vita residua media
cresce con $\tau$, come quando le pause sono di due specie, l’attesa filtra le
pause brevi; se $D$ ha distribuzione geometrica, la vita residua non dipende da
$\tau$, e conviene staccare sempre oppure mai.

`````

Mettiamo alla prova la politica a tempo su pause di distribuzione nota: nove su
dieci sono brevi (quattro cicli in media) e una su dieci è lunga (quattrocento
cicli in media), con il pareggio a trenta cicli. Poi ripetiamo la prova su
pause con la stessa media, ma senza memoria, cioè tali che ogni ciclo di pausa
abbia la stessa probabilità di essere l’ultimo.

```python
import numpy as np

rng = np.random.default_rng(0)
n = 100_000
# le pause di un'unità di calcolo, in cicli: nove su dieci brevi, una lunga
lunga = rng.random(n) < 0.1
due_specie = np.where(lunga, rng.geometric(1 / 400, n), rng.geometric(1 / 4, n))
# stessa media, ma ogni ciclo fermo ha la stessa probabilità di essere l'ultimo
senza_memoria = rng.geometric(1 / due_specie.mean(), n)

fuga = 1.0       # dispersione in un ciclo passato acceso e fermo
costo = 30.0     # energia per staccare l'unità e riattaccarla
print(f"pausa media {due_specie.mean():.2f} cicli,"
      f" pareggio {costo / fuga:.0f} cicli")

def risparmio(pause, attesa):
    """Stacca dopo `attesa` cicli fermi: dispersione risparmiata, al netto."""
    staccate = pause > attesa
    netto = fuga * (pause[staccate] - attesa).sum() - costo * staccate.sum()
    return netto / (fuga * pause.sum()), staccate.mean()

for nome, pause in [("due specie", due_specie),
                    ("senza memoria", senza_memoria)]:
    print(nome)
    for attesa in [0, 10, 30, 100]:
        r, quota = risparmio(pause, attesa)
        print(f"  attesa {attesa:3d}: risparmiato {r:6.1%} della dispersione,"
              f" staccate {quota:6.1%} delle pause")
    migliore = max(range(301), key=lambda a: risparmio(pause, a)[0])
    print(f"  attesa migliore fra 0 e 300 cicli: {migliore}")
```

```text
pausa media 44.47 cicli, pareggio 30 cicli
due specie
  attesa   0: risparmiato  32.5% della dispersione, staccate 100.0% delle pause
  attesa  10: risparmiato  79.9% della dispersione, staccate  15.2% delle pause
  attesa  30: risparmiato  78.9% della dispersione, staccate   9.5% delle pause
  attesa 100: risparmiato  66.3% della dispersione, staccate   7.9% delle pause
  attesa migliore fra 0 e 300 cicli: 15
senza memoria
  attesa   0: risparmiato  32.5% della dispersione, staccate 100.0% delle pause
  attesa  10: risparmiato  26.0% della dispersione, staccate  79.5% delle pause
  attesa  30: risparmiato  16.6% della dispersione, staccate  50.5% delle pause
  attesa 100: risparmiato   3.4% della dispersione, staccate  10.2% delle pause
  attesa migliore fra 0 e 300 cicli: 0
```

Staccare subito fa risparmiare il 32,5% della dispersione in tutti e due i
casi, perché il risultato dipende soltanto dalla media: ogni pausa costa trenta
cicli e ne fa risparmiare in media 44,47. Con le pause di due specie, aspettare
dieci cicli porta il risparmio al 79,9% staccando il 15,2% delle pause, cioè
con un risveglio ogni sette pause circa invece che a ogni pausa. L’attesa
migliore è di quindici cicli; oltre, il risparmio torna a scendere, perché
anche le pause lunghe vengono staccate in ritardo. Con le pause senza memoria,
invece, aspettare peggiora soltanto il risultato, e l’attesa migliore è zero.

## Il biglietto vincente, e perché non ci salva

Se alla fine resta una rete che funziona con un decimo dei pesi, perché si è
dovuto addestrare quella grande? Non si potrebbe partire direttamente da quella
piccola?

La risposta si trova nella {doc}`sezione su overfitting e
validazione </MachineLearning/overfitting-validazione>`, nel punto in cui
mostra quanto male il numero di parametri misuri la complessità di un modello.
La sottorete potata funziona se la si riaddestra partendo dai valori iniziali
che aveva (sulle reti grandi, dai valori di poche iterazioni dopo l’inizio),
mentre se la si reinizializza a caso non impara altrettanto bene.

In altri termini, a essere buono non era il collegamento in sé, ma il
collegamento insieme al suo valore iniziale. Da qui viene il nome dell’idea,
l’ipotesi del biglietto vincente: fra i milioni di collegamenti di una rete
grande, inizializzati a caso, qualcuno è già disposto bene per il compito, e
addestrare la rete grande è come comprare tutti i biglietti di una lotteria per
ritrovarsi in mano quello vincente.

Per l’efficienza la conseguenza è che il risparmio che si vorrebbe, cioè
addestrare direttamente la rete piccola, non si può ottenere. Per sapere quali
sono i biglietti vincenti, infatti, bisogna prima fare l’estrazione: addestrare
la rete grande, e per giunta più volte se si pota in più passate. Tutti i
risultati della potatura (novanta pesi su cento tolti, un punto di accuratezza
perso) si ottengono dopo un addestramento intero, non al suo posto. [La
potatura comprime un modello che esiste già, ma non insegna a costruirne uno
piccolo]{.pt-matita}.

Questa conclusione ha però due riserve, che la restringono senza ribaltarla. La
prima riguarda la potatura di unità intere: l’architettura che ne risulta,
addestrata da zero abbastanza a lungo, spesso eguaglia il
modello potato e rifinito {cite}`liu2019rethinking`. In quel caso la potatura
ha trovato una forma della rete più che dei pesi, e quella forma si può
addestrare partendo da zero.

La seconda riserva è che la maschera, cioè la scelta dei pesi da tenere, si
può cercare anche senza addestrare prima la rete densa: si può potare
all’inizializzazione, oppure cambiare la maschera durante l’addestramento
tenendo fisso il numero di pesi {cite}`evci2020rigging`. I metodi del primo
tipo, però, restano in accuratezza sotto la potatura fatta dopo
l’addestramento {cite}`frankle2021pruning`, e i secondi
fanno risparmiare calcoli solo se la moltiplicazione salta gli zeri, cioè alle
stesse condizioni della sparsità non strutturata, quella con gli zeri in
posizioni qualunque.

## Le due leve insieme

Le leve si possono comporre, ma [la perdita complessiva non è la somma delle
perdite singole]{.pt-matita}, e non si sa in anticipo se sarà maggiore o minore
di quella somma. Per verificarlo abbiamo già tutto quello che serve: prendiamo
la rete, la potiamo al novanta per cento riaddestrandola, e poi arrotondiamo a
quattro bit i pesi rimasti con la funzione `quantizza` della {doc}`sezione
sulla quantizzazione <meno-bit>`.

```python
def stato_pieno():
    """Rimette la rete com'era dopo il primo addestramento."""
    with torch.no_grad():
        for p, originale in zip(rete.parameters(), pieni):
            p.copy_(originale)


def arrotonda(bit=4, gruppo=64):
    with torch.no_grad():
        for p in rete.parameters():
            if p.dim() == 2:
                p.copy_(quantizza(p, bit, gruppo))     # dalla sezione di prima


def pota_e_riaddestra(frazione=0.9):
    """Azzera in ogni matrice la frazione dei pesi piu' piccoli, e riaddestra
    tenendo i tagli."""
    maschere = []
    with torch.no_grad():
        for p in [q for q in rete.parameters() if q.dim() == 2]:
            k = int(frazione * p.numel())
            soglia = p.abs().flatten().kthvalue(k).values
            m = (p.abs() >= soglia).float()
            p *= m
            maschere.append(m)
    addestra(rete, 300, maschere)


stato_pieno()
print(f"rete intera:                {accuratezza(rete):.1f}%")
stato_pieno()
arrotonda()
print(f"solo quattro bit:           {accuratezza(rete):.1f}%")
stato_pieno()
pota_e_riaddestra()
print(f"solo potata al 90%:         {accuratezza(rete):.1f}%")
potata = [p.detach().clone() for p in rete.parameters()]
arrotonda()
print(f"potata e poi a quattro bit: {accuratezza(rete):.1f}%")
```

```text
rete intera:                97.8%
solo quattro bit:           98.0%
solo potata al 90%:         96.9%
potata e poi a quattro bit: 96.7%
```

Arrotondare da solo fa guadagnare due decimi, che sono rumore, mentre potare da
solo fa perdere 0,9 punti. Potare e arrotondare insieme fanno perdere 1,1
punti, cioè più della somma algebrica dei due effetti presi separatamente, che
è 0,7. Su un campione di prova di cinquecentoquaranta cifre, lo scarto in più
corrisponde a due cifre classificate male.

Ripartendo da un'altra inizializzazione, però, lo scarto cambia anche di segno.
Lo si vede rifacendo le stesse quattro prove su cinque reti addestrate da
partenze diverse; i costi sono misurati in punti di accuratezza, rispetto alla
rete intera di ciascuna partenza:

```python
print(f"{'partenza':>8} {'solo 4 bit':>11} {'solo potata':>12} "
      f"{'tutte e due':>12} {'somma':>6}")
for seme in range(5):
    rete = addestra(costruisci(seme), 600)
    pieni = [p.detach().clone() for p in rete.parameters()]
    intera = accuratezza(rete)
    arrotonda()
    solo_bit = intera - accuratezza(rete)
    stato_pieno()
    pota_e_riaddestra()
    solo_potata = intera - accuratezza(rete)
    arrotonda()
    tutte = intera - accuratezza(rete)
    print(f"{seme:>8} {solo_bit:>+11.1f} {solo_potata:>+12.1f} "
          f"{tutte:>+12.1f} {solo_bit + solo_potata:>+6.1f}")
```

```text
partenza  solo 4 bit  solo potata  tutte e due  somma
       0        -0.2         +0.9         +1.1   +0.7
       1        +0.0         +1.7         +1.3   +1.7
       2        -0.2         +1.1         +1.5   +0.9
       3        +0.0         +0.2         +0.9   +0.2
       4        +0.6         +1.5         +1.7   +2.0
```

Sulle cinque partenze la perdita composta supera la somma delle due perdite in
tre casi, e le resta sotto negli altri due. Si noti che la somma si calcola
prima di arrotondare, per cui l’ultima riga dà 2,0 e non 2,1. Quale dei due
casi si presenti non si sa in anticipo, e per questo il **budget di errore**,
cioè la perdita complessiva che ci si può permettere, non si può ripartire a
tavolino fra le leve.

Il risultato resta comunque molto vantaggioso: un decimo dei pesi diversi da
zero e un ottavo dei bit per ciascuno, perdendo poco più di un punto di
accuratezza. Quanto valga questo risultato in byte dipende dal formato in cui
si salva la rete, perché ogni peso conservato deve portare con sé il proprio
indirizzo.

Componendo le due leve emerge anche un difetto che nessuna delle due mostrava
da sola, e che non produce nessun messaggio d'errore. Dopo la potatura, interi
gruppi di sessantaquattro pesi sono tutti a zero. Senza la riga di protezione
di `quantizza`, la scala di quei gruppi vale zero, e la divisione per zero
riempie la rete di valori non numerici; da quel momento `argmax` sceglie sempre
la stessa cifra. Lo si vede rifacendo l'arrotondamento della rete potata, ma
senza la protezione.

```python
# un gruppo tutto di zeri ha massimo zero, e 0 / 0 da' `nan`
livello = 2 ** (4 - 1) - 1                     # quattro bit
vuoti = 0
with torch.no_grad():
    for p, salvato in zip(rete.parameters(), potata):
        p.copy_(salvato)
        if p.dim() == 2:
            f = p.reshape(p.shape[0], -1, 64)
            massimo = f.abs().amax(-1, keepdim=True)     # senza `clamp`
            vuoti += int((massimo == 0).sum())
            q = torch.round(f / massimo * livello).clamp(-livello - 1, livello)
            p.copy_((q * massimo / livello).reshape(p.shape))
zero = (yte == 0).float().mean() * 100
print(f"gruppi da 64 tutti a zero:       {vuoti}")
print(f"accuratezza senza protezione:    {accuratezza(rete):.1f}%")
print(f"cifra 0 fra gli esempi di prova: {zero:.1f}%")
```

```text
gruppi da 64 tutti a zero:       201
accuratezza senza protezione:    8.3%
cifra 0 fra gli esempi di prova: 8.3%
```

I gruppi tutti a zero sono duecentouno, e l'accuratezza si ferma all’8,3%.
Questo valore non corrisponde a risposte date a caso, che darebbero il dieci
per cento, ma alla frequenza dello zero fra gli esempi di prova. In altre
parole, la rete risponde «zero» a tutto. È questo il motivo della riga di
protezione nella funzione `quantizza`.

In definitiva, di tutte e tre le leve la potatura non strutturata, quella che
toglie i singoli pesi, è quella con il divario più grande fra il risparmio
sulla carta e quello reale. La promessa è enorme e il costo in accuratezza è
basso, ma in mezzo c’è la moltiplicazione densa, che dagli zeri non trae alcun
vantaggio.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Potare vuol dire mettere a zero i pesi più piccoli. Il taglio da solo
  distrugge la rete, e a salvarla è il riaddestramento che tiene i tagli:
  togliendo nove pesi su dieci l’accuratezza passa da 97,8% a 39,3%, e dopo
  trecento passi di riaddestramento risale a 96,9%.
- La potatura, però, mantiene meno di quanto promette. Con il novantacinque per
  cento di zeri le moltiplicazioni utili sono una su venti, ma il calcolatore
  le esegue tutte e venti lo stesso: 268 milioni in tutti e due i casi, di cui
  255 milioni per zero, perché il calcolatore non guarda i numeri.
- Lo spazio su disco si guadagna se gli zeri sono tanti, perché ogni numero
  conservato deve portare con sé il suo indirizzo: con metà zeri il risparmio
  sparisce. Per guadagnare anche tempo bisogna togliere i pesi a blocchi (un
  neurone intero, cioè una riga intera della griglia): allora la rete è davvero
  più piccola, ma si eliminano anche pesi utili che si trovavano nella riga
  sbagliata.
- Un chip costruito apposta può invece saltare gli zeri, nei pesi e negli
  ingressi, se conserva i numeri in un formato con le etichette delle
  posizioni. Servono però anche zeri di riempimento, code e smistamento, e
  quando gli zeri sono pochi un chip che moltiplica tutto è più veloce.
- Davanti a uno zero il banco che lo riceve può anche limitarsi a restare
  fermo: si risparmia energia, ma non tempo. Un banco senza lavoro può smettere
  di sentire il battito, oppure farsi chiudere anche la valvola dell’acqua, che
  ferma le gocce ma conviene solo per pause più lunghe del pareggio.
- Dall’ipotesi del biglietto vincente, raccontata nella {doc}`sezione su
  overfitting e validazione </MachineLearning/overfitting-validazione>`, qui si
  ricava una sola conseguenza: per sapere quali collegamenti tenere bisogna
  prima addestrare la rete grande. La potatura comprime un modello che esiste
  già; al più, quando toglie neuroni interi, insegna la forma di un modello più
  piccolo.
- Potare e poi arrotondare fa perdere più della somma delle due perdite in tre
  partenze su cinque, e meno nelle altre due: quanto si perde mettendo insieme
  le leve non si sa in anticipo, e va misurato.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- La potatura per grandezza ordina i pesi per $|w_i|$ e azzera quelli sotto una
  soglia percentile. Poggia su quattro approssimazioni, tutte e quattro note
  come false: lo sviluppo arrestato al secondo ordine, la rete supposta in un
  minimo, l’Hessiana supposta diagonale (le tre di *Optimal Brain Damage*, che
  le introduce proprio per superare l’ordinamento per grandezza) e la diagonale
  supposta uniforme, la quarta, che serve solo a ricondursi a $|w_i|$.
- Il riaddestramento con maschera fissa è la parte indispensabile: la rete
  potata si allontana dal minimo verso cui l'addestramento l'aveva portata, e i
  superstiti vanno riportati in un minimo della funzione ristretta. A sparsità
  0,9 l’accuratezza è del 39,3% subito dopo il taglio e del 96,9% dopo il
  riaddestramento.
- La sparsità non strutturata riduce i parametri ma non il tempo, perché un
  kernel GEMM denso esegue lo stesso numero di prodotti qualunque sia il numero
  di operandi nulli: a sparsità 0,95 il lavoro utile è un ventesimo e quello
  eseguito è identico. Passare a un formato sparso vuol dire cambiare kernel, e
  conviene o no a seconda della densità e dell’hardware (su CPU il pareggio di
  velocità è intorno al venti per cento di densità); anche lo spazio si
  risparmia solo sotto il pareggio degli indici, il cinquanta per cento di
  densità in CSR con valori e indici a 32 bit. La sparsità strutturata rimuove
  unità intere e dà un guadagno reale su qualunque macchina, a un costo
  maggiore in accuratezza. Gli schemi a densità fissa locale, come il 2:4
  {cite}`mishra2021accelerating`, sono il compromesso imposto dall’hardware:
  raddoppiano il picco delle moltiplicazioni ma accelerano un GEMM intero meno
  di due volte, e senza riaddestramento perdono più accuratezza della sparsità
  non strutturata al 50%.
- Gli acceleratori sparsi saltano gli zeri in hardware: EIE {cite}`han2016eie`
  con i pesi in CSC a indici relativi di 4 bit e le attivazioni non nulle
  trasmesse in broadcast, SCNN {cite}`parashar2017scnn` con il prodotto
  cartesiano dei non nulli e una crossbar verso gli accumulatori. Il costo sta
  negli indici e nello smistamento, e a densità alta (per SCNN, pesi e
  attivazioni ciascuno sopra l’85% circa) un acceleratore denso con gli stessi
  moltiplicatori è più veloce.
- Il gating risparmia energia, non cicli: il data gating agisce sugli operandi
  nulli (in Eyeriss la potenza dell’elemento di calcolo scende del 45%), il
  clock gating sul termine $p_{01} C_L V_{dd}^2 f_{clk}$ dei blocchi fermi, il
  power gating sulla dispersione, conveniente solo oltre il pareggio $D^* =
  E_{ov}/E_{leak}$; la politica a tempo rende se la vita residua delle pause
  cresce con l’attesa.
- L’ipotesi del biglietto vincente {cite}`frankle2019lottery` è trattata nella
  {doc}`sezione su overfitting e
  validazione </MachineLearning/overfitting-validazione>`, con i suoi due
  limiti: sulle reti grandi si riavvolge ai pesi di poche iterazioni dopo
  l’inizio {cite}`frankle2020linear`, e la maschera si ottiene addestrando la
  rete densa. Qui conta il secondo limite: la potatura viene dopo un
  addestramento completo della rete densa, e non lo sostituisce. Lo attenuano
  la potatura strutturata, la cui architettura si può addestrare da zero
  {cite}`liu2019rethinking`, e l’addestramento sparso dinamico
  {cite}`evci2020rigging`; la potatura all’inizializzazione resta sotto quella
  fatta dopo l’addestramento {cite}`frankle2021pruning`.
- Le leve si possono comporre, ma i loro costi non si sommano: potare al 90% e
  arrotondare a quattro bit dà una perdita maggiore della somma delle due in
  tre partenze su cinque, e minore nelle altre due. Il budget di errore si
  misura sul modello composto.
```

`````
