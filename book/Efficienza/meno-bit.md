---
titolo_ricerca: "Quantizzazione: meno bit, che cosa si perde"
descrizione: "Come funziona la quantizzazione dei modelli: quanto si sbaglia
  arrotondando, quanti bit servono, le componenti anomale, gli otto bit in
  virgola mobile."
---
# Meno bit: che cosa si perde arrotondando

Al supermercato nessuno somma i prezzi fino ai centesimi. Chi fa il conto a
mente arrotonda: due e novantacinque diventa tre, uno e dieci diventa uno. Alla
cassa il totale calcolato così è sbagliato di qualche decina di centesimi su
settanta euro. Nessuno se ne lamenta, perché il conto a mente serve a
rispondere a una sola domanda («mi bastano i soldi?»), e un errore così piccolo
non cambia la risposta.

Con i pesi di un modello si fa la stessa cosa, e per la stessa ragione. Ogni
peso è un numero con circa sette cifre significative, ma nessun peso si usa da
solo: è uno degli addendi di una somma di migliaia di termini, e alla somma
segue una decisione. Conservare tutte le cifre di ciascun addendo equivale
quindi a contare i centesimi.

## Arrotondare, e di quanto si sbaglia

Arrotondare un numero vuol dire sostituirlo con il multiplo più vicino di una
quantità fissata, il **passo** $s$. L’errore su ciascun numero è quindi al più
$s/2$, cioè metà del passo. In altri termini, [scegliere il passo vuol dire
scegliere di quanto si è disposti a sbagliare]{.pt-matita}.

`````{tab} Elementare

Mentre fai la spesa tieni il conto a mente, e arrotondi ogni prezzo: segni 1,50
per un pacco di riso da 1,29, e 3,50 per una confezione d’acqua da 3,60. Il
passo che hai scelto è mezzo euro, e usi solo i suoi multipli. Ogni prezzo
diventa il multiplo più vicino, quindi su ciascuno sbagli al massimo
venticinque centesimi, cioè metà del passo. Questo errore massimo è lo stesso
per tutti i prezzi: venticinque centesimi sul riso, che costa poco più di un
euro, e venticinque centesimi su una bottiglia di champagne da cento euro.

Su trenta prodotti il caso peggiore sarebbe sbagliare ogni volta di venticinque
centesimi nello stesso verso, per un totale di sette euro e mezzo. Non ti
capita mai, perché arrotondi alcuni prezzi in su e altri in giù, senza una
regola, e gli errori in parte si compensano: il totale è sbagliato solo di
qualche decina di centesimi. L’errore sul totale, inoltre, cresce lentamente
con il numero dei prodotti. Se i prodotti diventano dieci volte di più,
l’errore diventa poco più di tre volte più grande (la radice quadrata di
dieci); perché diventi dieci volte più grande, i prodotti devono diventare
cento volte di più. In una rete neurale succede lo stesso: la rete non usa mai
un peso da solo, ma ne somma centinaia, e nella somma gli errori di
arrotondamento in parte si compensano.

Questo ragionamento vale finché il totale è grande. A renderlo piccolo possono
essere i resi, cioè importi che si sottraggono invece di aggiungersi. Senza
resi, trenta importi da una decina di euro danno un totale di trecento euro, e
su trecento euro un errore di mezzo euro non si nota. Se metà degli importi
sono resi, acquisti e resi quasi si pareggiano e il totale diventa piccolo,
poniamo quaranta euro: adesso il mezzo euro comincia a vedersi. Se poi i resi
coprono quasi tutta la spesa, paghi un euro, e l’errore, che è rimasto lo
stesso, vale la metà di quello che paghi.

L’arrotondamento è sempre lo stesso: a cambiare è il totale, che è diventato
piccolo. Anche in una rete i numeri da sommare possono cancellarsi quasi tutti
a vicenda, come gli acquisti e i resi: allora il risultato è piccolo, e lo
stesso errore ne diventa una parte grande.

Il passo, però, non puoi sceglierlo liberamente: dipende da quanti valori
diversi puoi scrivere, e questo numero è fissato dai bit. Con quattro bit, ad
esempio, i valori sono sedici in tutto, come sedici gradini. Uno è lo zero.
Otto stanno sotto lo zero e servono per i resi: un reso da mille euro è
lontano dallo zero quanto una spesa da mille, ma dalla parte opposta. Sopra lo
zero restano sette gradini. Se il prodotto più caro costa tremilacinquecento
euro, per arrivare a quel prezzo in sette gradini ogni gradino deve valere
cinquecento euro. In altre parole, il prodotto più caro decide il passo di
tutti gli altri.

Potresti anche scegliere un gradino più stretto. In questo caso il prezzo più
alto resterebbe oltre l’ultimo gradino, e dovresti segnarlo più basso di quanto
è. In cambio tutti gli altri prezzi si arrotonderebbero con un passo più
piccolo. Questa scelta conviene soltanto quando i prezzi che restano oltre
l’ultimo gradino sono pochi, e lo superano di poco.

Quando nel carrello non c’è nemmeno un reso, gli otto gradini sotto lo zero
(metà di quelli disponibili) restano inutilizzati. In questo caso puoi
spostarli tutti dalla parte degli acquisti: i gradini utili passano così da
sette a quindici senza aggiungere un bit. L’unica cosa in più da annotare, e
da portare con te, è quale gradino corrisponde allo zero.

Questo modo di arrotondare non funziona più con un carrello che contiene trenta
prodotti da pochi euro e, sotto, un televisore da tremila. Il passo deve
arrivare fino al prezzo del televisore, quindi diventa molto grande, e tutti i
prodotti da pochi euro si arrotondano a zero. Il conto che hai in mente dice
tremila euro esatti, ma alla cassa ne paghi tremilasettanta. Il televisore ha
il prezzo giusto ed è al suo posto nel carrello: a sbagliare è il passo, che è
uno solo per tutti i prodotti.

`````

`````{tab} Superiore

La **quantizzazione** (*quantization*) a $b$ bit rappresenta un insieme di
numeri reali con un numero fisso di livelli interi. La forma più usata è quella
**simmetrica**, nella quale si fissa una scala $s$, il passo fra due livelli
consecutivi, e si pone

$$
q = \mathrm{round}\!\left(\frac{w}{s}\right), \qquad \hat{w} = s\,q,
\qquad s = \frac{\max_i |w_i|}{2^{b-1} - 1}.
$$

Ne segue che l’errore di arrotondamento su ciascun peso, cioè la differenza fra
il peso e il valore ricostruito, soddisfa $|w - \hat{w}| \le s/2$. Questo
limite non dipende da $w$: è una proprietà del passo, non del numero.

Con la scala calcolata dal massimo i livelli utilizzati sono $2^b - 1$: a
quattro bit, ad esempio, sono quindici. Il livello più negativo non viene mai
raggiunto, perché la scala è calibrata proprio sul valore assoluto più grande.

Calcolare la scala dal massimo, però, è solo una scelta fra tante, e a pochi
bit non è la migliore. In alternativa si fissa un tetto $c < \max_i |w_i|$, si
pone $s = c/(2^{b-1}-1)$ e si tronca $q$ a $\pm(2^{b-1}-1)$. In questo modo i
pochi pesi oltre il tetto hanno un errore pari a $|w| - c$, detto errore di
*saturazione*, mentre tutti gli altri si arrotondano con un passo più piccolo.
Il tetto che minimizza l’errore quadratico è quello che bilancia i due
contributi. Per distribuzioni note Banner e colleghi lo ricavano in forma
chiusa {cite}`banner2019post`; nel paragrafo «Quanti bit servono davvero» lo si
cerca sui pesi della prova, per ogni numero di bit.

Il troncamento funziona perché i valori sacrificati sono pochi e non portano
informazione decisiva. Quando l’informazione sta proprio in quei valori,
come accade con le componenti anomale delle attivazioni dei modelli
linguistici, troncarli vuol dire sbagliare i numeri che contano.

Ciò che interessa, però, è l’errore sull’uscita, non quello sul singolo
peso. Se il passo non supera un paio di deviazioni standard dei pesi, l’errore
di arrotondamento $e = \hat{w} - w$ si comporta come una variabile aleatoria
uniforme su $[-s/2,\, s/2]$, scorrelata dal peso, con

$$
\mathbb{E}[e] = 0, \qquad \operatorname{Var}(e) = \frac{1}{s}\int_{-s/2}^{s/2} u^2\,\mathrm{d}u = \frac{s^2}{12}.
$$

Consideriamo ora un prodotto scalare $\sum_i w_i x_i$. Con i pesi arrotondati
il suo errore è $\sum_i e_i x_i$. Se gli $e_i$ sono indipendenti fra loro e
dagli ingressi, la varianza dell’errore è $n\,\frac{s^2}{12}\,\mathbb{E}[x^2]$,
e la sua ampiezza cresce quindi come $\sqrt{n}$. Se anche i pesi e gli ingressi
sono indipendenti e a media nulla, il segnale ha varianza
$n\,\sigma_w^2\,\mathbb{E}[x^2]$. L’errore relativo sull’uscita, cioè il
rapporto fra l’ampiezza dell’errore e quella del segnale, vale

$$
\frac{s}{\sqrt{12}\,\sigma_w} = \frac{\max_i |w_i|}{\sqrt{12}\,\sigma_w\,(2^{b-1}-1)},
$$

che non dipende da $n$ e si dimezza a ogni bit in più (sono i circa sei decibel
per bit della teoria del segnale). La formula prevede i valori della tabella
degli errori per numero di bit. In particolare, su $256 \times 512$ pesi
gaussiani il massimo vale circa $4{,}6\,\sigma_w$ (lo stampa il codice che
confronta le due scale), e a quattro bit la formula dà
$4{,}6/(7\sqrt{12}) \approx 19\%$. Con una scala ogni sessantaquattro pesi, al
massimo globale si sostituisce il massimo tipico di un gruppo, circa
$2{,}6\,\sigma_w$. Il rapporto fra i due massimi è il fattore costante che
separa le due colonne della tabella.

Perché l’errore relativo non si accumuli, però, occorre che anche il segnale
cresca come $\sqrt{n}$. Questa è un’ipotesi sugli ingressi, non sugli
arrotondamenti: è verificata se i termini $w_i x_i$ sono incoerenti fra loro,
cioè se si cancellano in parte, come in una somma di numeri a segno casuale.

Di solito questa ipotesi si dà per scontata, ma non sempre vale: un neurone
addestrato allinea $\mathbf{w}$ alla configurazione che deve riconoscere.
Quando l’ingresso coincide con quella configurazione, il segnale cresce come
$n$ e l’errore relativo diminuisce. Quando invece l’ingresso è quasi
ortogonale ai pesi, il segnale quasi si annulla e l’errore relativo aumenta di
molto. Fra questi due casi estremi, a parità di errore sui pesi, l’errore
relativo sull’uscita può variare di ordini di grandezza.

L’ipotesi del modello uniforme, invece, vale finché il passo non supera un paio
di deviazioni standard dei pesi. A quattro bit il passo è pari a due terzi di
deviazione standard e a tre bit a una deviazione e mezza: in entrambi i casi
resta sotto la soglia, e l’errore è centrato, scorrelato dal peso e con la
varianza $s^2/12$ del modello uniforme.

L’ipotesi cade quando i livelli sono così pochi che l’errore diventa correlato
con il peso. A due bit i livelli sono $-s$, $0$ e $s$, e il passo vale più di
quattro deviazioni standard: quasi tutti i pesi si arrotondano a zero, e
l’errore è in pratica $-w$, fortemente anticorrelato con il peso. A due bit,
tuttavia, la rete quantizzata è compromessa in ogni caso.

Il punto delicato è la scala: se la si calcola dal massimo in valore assoluto
del gruppo di numeri che la condividono, a determinarla è un solo elemento. Se
questo elemento è molto più grande degli altri, $s$ aumenta per tutti, e ogni
altro elemento del gruppo perde risoluzione in proporzione.

Finché ogni numero si arrotonda al livello più vicino, indipendentemente
dagli altri (*round-to-nearest*, RTN), tutti i rimedi agiscono sulla scala. La
si calcola da un tetto invece che dal massimo, oppure si modifica il gruppo che
la condivide: lo si restringe, o se ne escludono i pochi elementi anomali.

La forma usata finora è quella simmetrica, che presuppone numeri distribuiti
attorno allo zero. Quando non è così si usa la forma **asimmetrica**: le uscite
di una ReLU, ad esempio, sono tutte non negative, e con la forma simmetrica
metà dei livelli resterebbe inutilizzata. La forma asimmetrica aggiunge un
intero $z$, detto *zero-point*, cioè il livello che rappresenta il valore reale
zero:

$$
\hat{w} = s\,(q - z), \qquad q = \mathrm{round}(w/s) + z ,
$$

con $s = (\max_i w_i - \min_i w_i)/(2^b - 1)$, $z = \mathrm{round}(-\min_i w_i
/ s)$ e $q$ troncato a $[0,\, 2^b - 1]$. Su valori tutti non negativi la forma
simmetrica utilizza soltanto i livelli da $0$ a $2^{b-1}-1$, quella asimmetrica
tutti i $2^b$. Il passo scende quindi da $\max_i w_i/(2^{b-1}-1)$ a $(\max_i
w_i - \min_i w_i)/(2^b-1)$, che non supera $\max_i w_i/(2^b-1)$: al più poco
meno della metà del passo simmetrico, come se si disponesse di un bit in più.

Il meccanismo è lo stesso della forma simmetrica: a determinare il passo sono
sempre gli estremi del gruppo. Nella forma simmetrica basta il più grande in
valore assoluto, in quella asimmetrica servono tutti e due; in cambio il gruppo
può stare tutto da una stessa parte dello zero. È la forma con cui la
{doc}`sezione su come si serve un modello </MLOps/deployment-e-serving>`
descrive l’uso di `int8` in produzione {cite}`jacob2018quantization`. Da qui in
avanti, però, si adotta la forma simmetrica, che richiede una formula in meno.

`````

## Quanti bit servono davvero

Quanti bit servano si stabilisce con una misura, e la risposta non è quella che
si sente ripetere, «i modelli girano a quattro bit».

Si prende una matrice di pesi, la si arrotonda a un certo numero
di bit e si calcola di quanto cambia il risultato della moltiplicazione, che è
l’unica cosa che il resto della rete riceve.

Il passo prende anche il nome di **scala**, e il risultato dipende da quali
pesi la condividono. Per questo il calcolo si esegue in due modi: con una sola
scala per tutta la matrice, e con una scala ogni sessantaquattro pesi.

```python
import torch

torch.manual_seed(0)
# un thread solo: due esecuzioni di fila danno lo stesso numero. Su un'altra
# macchina le ultime cifre ballano, perche' cambia l'ordine delle somme
torch.set_num_threads(1)


def quantizza(t, bit, gruppo=None):
    """Porta i numeri sui 2**bit - 1 livelli interi da -livello a livello, e
    li riporta indietro.

    Con `gruppo` la scala non e' una per tutto il tensore, ma una ogni
    `gruppo` numeri consecutivi lungo l'ultima dimensione."""
    livello = 2 ** (bit - 1) - 1          # il passo e' massimo / livello
    if gruppo is None:
        massimo = t.abs().max()
        return (torch.round(t / massimo * livello).clamp(-livello - 1, livello)
                * massimo / livello)
    f = t.reshape(*t.shape[:-1], -1, gruppo)
    # il `clamp` sul denominatore non e' pedanteria: se un gruppo e' tutto di
    # zeri il massimo vale zero e la divisione restituisce `nan` senza avvisare.
    # Non succede sui pesi di una rete addestrata; succede eccome su una rete
    # potata, come mostra la sezione sulla potatura
    massimo = f.abs().amax(-1, keepdim=True).clamp(min=1e-12)
    return (torch.round(f / massimo * livello).clamp(-livello - 1, livello)
            * massimo / livello).reshape(t.shape)


W = torch.randn(256, 512)
x = torch.randn(512, 64)
vero = W @ x


def errore(Wq):
    """Di quanto cambia il risultato, in percentuale."""
    return ((Wq @ x - vero).norm() / vero.norm() * 100).item()


print(f"{'bit':>4} {'una scala per tutto':>21} {'una scala ogni 64 pesi':>24}")
for bit in (8, 6, 4, 3):
    print(f"{bit:>4} {errore(quantizza(W, bit)):>20.2f}% "
          f"{errore(quantizza(W, bit, 64)):>23.2f}%")

quattro = quantizza(W, 4) @ x - vero      # gli errori a quattro bit, scala sola
print(f"a 4 bit, uscite che sbagliano piu' del proprio valore: "
      f"{(quattro.abs() > vero.abs()).float().mean() * 100:.1f}%")

# i due massimi che dettano il passo: di tutta la matrice e, in media, di un
# gruppo da 64
sigma = W.std()
gruppi = W.reshape(256, -1, 64).abs().amax(-1)
print(f"massimo di tutta la matrice: {W.abs().max() / sigma:.2f} sigma")
print(f"massimo di un gruppo da 64, in media quadratica: "
      f"{gruppi.pow(2).mean().sqrt() / sigma:.2f} sigma")
```

```text
 bit   una scala per tutto   una scala ogni 64 pesi
   8                 1.04%                    0.60%
   6                 4.22%                    2.43%
   4                18.71%                   10.77%
   3                43.36%                   24.96%
a 4 bit, uscite che sbagliano piu' del proprio valore: 11.9%
massimo di tutta la matrice: 4.56 sigma
massimo di un gruppo da 64, in media quadratica: 2.63 sigma
```

A otto bit l’uscita dello strato cambia dell’uno per cento, e a sei bit la
variazione è ancora sotto il cinque per cento: fino a sei bit, quindi,
l’arrotondamento altera poco il risultato. A quattro bit non è più così.

Il diciotto e sette per cento che si legge a quattro bit, con una scala sola, è
il rapporto fra la lunghezza del vettore degli errori e quella del vettore dei
risultati esatti. Vuol dire che l’uscita tipica dello strato si discosta di
quasi un quinto dal valore che dovrebbe avere. È uno scostamento grande, non
una differenza all’ultima cifra, e la rete lo usa come se fosse il risultato
esatto.

La distribuzione dell’errore fra le uscite, poi, è peggiore di quanto questo
numero lasci intendere. Più di un’uscita su nove, l’11,9%, ha un errore
maggiore del proprio valore. Sono le uscite più piccole, cioè quelle per cui
basta poco a cambiare una decisione. Lo strato successivo riceve questi numeri
e vi aggiunge il proprio errore. Non esiste una formula semplice che dica
quanto lo scostamento cresca lungo una rete di trenta strati, perché dipende
dall’operazione che ciascuno strato esegue; di certo, però, lungo la rete lo
scostamento non diminuisce.

La misura su un solo strato, d’altra parte, non dice quanta accuratezza si
perda. La perdita dipende da quanto sono stretti i margini delle decisioni che
seguono, e si misura sul modello. Ad esempio, la rete che legge le cifre nella
{doc}`sezione sulla potatura <meno-pesi>`, arrotondata a quattro bit con una
scala ogni sessantaquattro pesi, classifica bene quanto prima.

La frase «i modelli girano a quattro bit», quindi, non descrive un
arrotondamento con una scala sola: per arrivare a quattro bit serve qualche
accorgimento in più.

Il primo accorgimento, e il meno costoso, è quello della colonna di destra:
invece di una sola scala per centotrentamila pesi se ne conserva una ogni
sessantaquattro. Il costo è la memoria occupata dalle scale. A quattro bit
sessantaquattro pesi occupano trentadue byte, e una scala scritta in sedici bit
ne occupa due: il sei per cento in più. In cambio l’errore si divide per un
fattore 1,74, lo stesso a otto bit come a tre.

Il fattore si spiega con il modo in cui si fissa il passo: a determinarlo è il
peso più grande del gruppo, e i due massimi stampati dal codice lo confermano.
Su tutta la matrice il massimo vale 4,56 deviazioni standard, mentre in un
gruppo da sessantaquattro pesi vale 2,63 in media quadratica. Il rapporto, 4,56
diviso 2,63, è 1,73, quasi uguale al fattore di cui si riduce l’errore. [Più
piccolo è il gruppo che condivide il passo, meno un elemento grande può
danneggiare i suoi vicini]{.pt-matita}.

Esiste un secondo modo di ridurre il passo, che non richiede scale in più: lo
si sceglie più piccolo di quanto richiederebbe il peso più grande, cioè lo si
calcola da un tetto più basso del massimo. I pochi pesi oltre il tetto
finiscono sull’ultimo livello, mentre tutti gli altri si arrotondano con
un passo più piccolo. Il tetto si cerca sui soli pesi: si provano i valori fra
una e cinque deviazioni standard, e si sceglie quello che dà l’errore più
piccolo sui pesi. Poi si misura il suo effetto sull’uscita.

```python
def tagliata(t, bit, tetto):
    """Una scala sola, presa dal tetto invece che dal peso piu' grande:
    quello che sta oltre il tetto finisce sull'ultimo gradino."""
    livello = 2 ** (bit - 1) - 1
    passo = tetto / livello
    return torch.round(t / passo).clamp(-livello, livello) * passo


print(f"{'bit':>4} {'tetto migliore':>16} {'errore':>8}")
for bit in (8, 6, 4, 3):
    tetti = [k / 100 * sigma for k in range(100, 501)]    # da 1 a 5 sigma
    tetto = min(tetti, key=lambda c: (tagliata(W, bit, c) - W).pow(2).sum())
    print(f"{bit:>4} {tetto / sigma:>10.2f} sigma "
          f"{errore(tagliata(W, bit, tetto)):>7.2f}%")
```

```text
 bit   tetto migliore   errore
   8       4.00 sigma    0.95%
   6       3.28 sigma    3.31%
   4       2.47 sigma   11.42%
   3       1.95 sigma   21.44%
```

A quattro bit il tetto a due deviazioni standard e mezzo porta l’errore dal
18,7% all’11,4%: è quasi il risultato di una scala ogni sessantaquattro pesi,
ottenuto senza nessuna scala in più da conservare. A tre bit il tetto fa meglio
dei gruppi. A otto bit serve a poco, perché il tetto migliore è appena
più basso del peso più grande. Il metodo funziona finché i valori oltre il
tetto sono pochi e non contano. Se invece il valore più grande è proprio quello
che decide il risultato, portarlo al tetto vuol dire sbagliare il numero che
conta di più: è il caso delle componenti anomale.

## Le poche componenti anomale

Nei pesi dei modelli linguistici grandi il problema del massimo che allarga il
passo per tutti si nota poco, e i pesi si arrotondano a otto bit senza
difficoltà {cite}`xiao2023smoothquant`. Non è così in tutte le reti. Nelle reti
piccole i pesi di canali diversi possono avere intervalli che differiscono di
oltre cento volte, e qualche peso anomalo rende meno precisi tutti gli altri
{cite}`jacob2018quantization`. Jacob e colleghi aggirano il problema
addestrando la rete con la quantizzazione simulata; il rimedio oggi più comune
è una scala per ogni canale, invece di una sola per tutto lo strato.

Nelle attivazioni dei modelli linguistici grandi, cioè nei numeri che passano
da uno strato al successivo, il problema è invece molto marcato. Le attivazioni
formano una fila di numeri, e ciascun numero della fila è una componente. Poche
componenti, di solito nelle stesse posizioni, arrivano a essere fino a venti
volte più grandi delle altre {cite}`dettmers2022llmint8`. Nell’esperimento che
segue il rapporto è fissato ancora più in alto, a trentasei volte, per rendere
visibile in dieci righe un effetto che nei modelli reali si accumula su molti
strati.

Le componenti così grandi rispetto alle altre sono dette
**componenti anomale** (*outlier*). Il rimedio è trattarle a parte: quelle
poche si conservano senza arrotondarle, e si arrotonda tutto il resto.

```python
X = torch.randn(64, 512)
enormi = [7, 133, 401]            # tre componenti su 512, lo 0,6 per cento
X[:, enormi] *= 60
atteso = X @ W.T


def errore_x(Xq):
    return ((Xq @ W.T - atteso).norm() / atteso.norm() * 100).item()


resto = [i for i in range(512) if i not in enormi]
misto = X.clone()
misto[:, resto] = quantizza(X[:, resto], 8)   # la scala si calcola senza le enormi

print(f"la componente normale piu' grande vale {X[:, resto].abs().max():.1f}")
print(f"la componente enorme piu' grande vale  {X[:, enormi].abs().max():.1f}")
print()
print(f"8 bit, una scala per tutto:           {errore_x(quantizza(X, 8)):6.2f}%")
print(f"8 bit, ma le tre enormi tenute intere: {errore_x(misto):6.2f}%")
```

```text
la componente normale piu' grande vale 4.7
la componente enorme piu' grande vale  167.6

8 bit, una scala per tutto:             7.28%
8 bit, ma le tre enormi tenute intere:   0.20%
```

[Basta conservare senza arrotondarle tre componenti su
cinquecentododici]{.pt-matita}, cioè lo 0,6 per cento dei numeri, e l’errore
scende da poco più del sette per cento a due decimi di punto. Nei modelli
linguistici dai 6,7 miliardi di parametri in su, è questo accorgimento che
permette di arrotondare a otto bit anche le attivazioni senza perdere
accuratezza; altrimenti se ne perde molta {cite}`dettmers2022llmint8`.
Trattare a parte le componenti anomale ha un costo ridotto, perché sono poche e
tendono a trovarsi nelle stesse posizioni.

`````{tab} Elementare

L’esperimento mostra che l’errore non era distribuito un po’ su ogni
componente. A causarlo erano tre componenti molto più grandi delle
altre, come il televisore nel carrello: per arrivare fino a loro il passo è
diventato largo, e tutte le altre sono state arrotondate male. Lo dimostra il
fatto che, togliendo dal gruppo soltanto quelle tre, l’errore diventa trentasei
volte più piccolo. Se la causa fosse stata distribuita fra tutte le componenti,
toglierne tre su cinquecentododici non avrebbe cambiato niente.

Questo non vuol dire che il problema si risolva sempre così. Il rimedio
funziona perché le componenti anomale sono poche. Se fossero molte non si
potrebbe più metterle da parte, e si tornerebbe a un passo largo per tutti.

Nell’esperimento le tre componenti erano note in partenza. Nei modelli reali
non c’è un elenco preparato prima: si esamina ogni fila di numeri appena
arriva, e si mettono da parte le componenti in cui un valore supera una
soglia. Le posizioni tendono a essere sempre le stesse, e per questo il
rimedio costa poco. È però una tendenza osservata, non un elenco fisso da cui
partire.

Il rimedio completo ha due parti: restringere il gruppo che condivide il passo,
e tenere fuori dal gruppo le poche componenti anomale. Altri metodi non le
tengono fuori, e prima di arrotondare trasformano i numeri in un modo che non
cambia il risultato finale. Uno sposta una parte della grandezza delle
componenti anomale nei pesi per cui vengono moltiplicate, che la sopportano
meglio. Un altro la distribuisce un poco su tutte le altre componenti, così che
nessuna resti molto più grande delle altre.

Sotto gli otto bit non bastano nemmeno le due parti insieme, e i metodi che
funzionano cambiano il modo di arrotondare. Per capirli torna utile il conto
della spesa. Il primo metodo arrotonda un prezzo alla volta e annota di quanto
ha sbagliato. Se arrotondando il primo prezzo lo ha aumentato di venti
centesimi, toglie quei venti centesimi dai prezzi ancora da arrotondare,
ripartendoli nel modo che disturba meno: così alla fine il totale torna.

Il secondo metodo tiene conto delle quantità. Se di un prodotto compri
cinquanta pezzi, un errore di venti centesimi sul suo prezzo sposta il conto di
dieci euro; lo stesso errore su un prodotto che compri una volta sola lo sposta
di venti centesimi. Al prezzo del prodotto da cinquanta pezzi si assegna allora
una scala tutta sua, con gradini piccoli, e gli altri prezzi si arrotondano con
gradini più grandi. Tutti e due i metodi, quindi, considerano l’effetto che
ogni numero ha sul totale, e non soltanto il suo valore.

`````

`````{tab} Superiore

Si osserva empiricamente che nei Transformer, oltre una certa grandezza del
modello, compaiono **caratteristiche anomale sistematiche** (*outlier
features*). Si tratta di un piccolo numero di dimensioni del canale nascosto,
che assumono valori fino a venti volte più grandi delle altre, in modo
sistematico fra token e fra ingressi. La loro esistenza era già nota
{cite}`kovaleva2021bert,bondarenko2021understanding`. La misura sui modelli
grandi e il metodo per aggirarle si devono al lavoro che ha reso
praticabile `int8` {cite}`dettmers2022llmint8`. La transizione è netta e
avviene intorno ai 6,7 miliardi di parametri, dove le caratteristiche anomale
compaiono in tutti gli strati e si concentrano in sei dimensioni. Poiché la
scala di quantizzazione è fissata dal massimo, quelle dimensioni comprimono
tutte le altre in pochi livelli.

Il metodo ha due parti. La prima è una granularità più fine della scala: al
posto della scala unica se ne usa una per ogni riga di $\mathbf{X}$ (una per
token) e una per ogni colonna di $\mathbf{W}^{\top}$ (una per unità d’uscita).
Ogni elemento del prodotto si riporta poi in virgola mobile moltiplicandolo per
le scale dei due vettori che lo hanno prodotto. Il gruppo che condivide il
passo si riduce così a un solo vettore, il più piccolo compatibile con un
prodotto matriciale fra interi. La seconda parte è la **decomposizione a
precisione mista** (*mixed-precision decomposition*), che tratta separatamente
i due sottospazi:

$$
\mathbf{X}\mathbf{W}^{\top} =
\underbrace{\mathbf{X}_{\mathcal{O}}\mathbf{W}_{\mathcal{O}}^{\top}}_{\text{a piena precisione}}
+ \underbrace{\mathbf{X}_{\bar{\mathcal{O}}}\mathbf{W}_{\bar{\mathcal{O}}}^{\top}}_{\text{a 8 bit}},
$$

dove $\mathcal{O}$ è l’insieme delle dimensioni anomale. Questo insieme non è
fissato una volta per tutte: si determina a ogni prodotto, come l’insieme
delle dimensioni che contengono almeno un valore sopra una soglia (nel lavoro
originale $\alpha = 6{,}0$). Il costo è che una frazione minuscola del prodotto
resta in virgola mobile; il vantaggio è che la scala della parte restante non è
più determinata dalle dimensioni anomale.

Anziché trattare a parte le caratteristiche anomale, come fa la decomposizione,
altri due metodi le eliminano prima dell’arrotondamento, con una trasformazione
che lascia invariato il prodotto. Il primo è SmoothQuant
{cite}`xiao2023smoothquant`, che divide ogni canale $j$ di $\mathbf{X}$ per un
fattore $s_j$ e moltiplica per lo stesso fattore la colonna $j$ di $\mathbf{W}$,

$$
\mathbf{X}\mathbf{W}^{\top} =
\big(\mathbf{X}\,\mathrm{diag}(\mathbf{s})^{-1}\big)
\big(\mathbf{W}\,\mathrm{diag}(\mathbf{s})\big)^{\top},
$$

così che una parte della difficoltà passa dalle attivazioni ai pesi, che la
tollerano meglio, e sia le une sia gli altri si arrotondano a otto bit. Il
secondo metodo è una rotazione ortogonale $\mathbf{Q}$, con
$\mathbf{X}\mathbf{W}^{\top} = (\mathbf{X}\mathbf{Q})
(\mathbf{W}\mathbf{Q})^{\top}$, che ridistribuisce ogni caratteristica anomala
su tutte le componenti. È ciò che fa FlashAttention-3 in FP8 su query e chiavi,
con una trasformata di Hadamard a segni casuali
{cite}`shah2024flashattention3` (la descrive la {doc}`sezione su FlashAttention
</GPU/flash-attention>`).

Sotto gli otto bit la decomposizione non basta più, e i metodi che funzionano
non trattano più l’arrotondamento come un’operazione locale, in cui ogni peso
si arrotonda indipendentemente dagli altri. **GPTQ** {cite}`frantar2023gptq`
cerca, strato per strato, i pesi quantizzati che riproducono meglio l’uscita su
un piccolo insieme di $m$ esempi di calibrazione. Gli esempi sono raccolti
nelle righe di
$\mathbf{X}_{\text{cal}} \in \mathbb{R}^{m \times d_{\text{in}}}$, come i token
nelle righe di $\mathbf{X}$ nella decomposizione, e il problema da risolvere è

$$
\arg\min_{\hat{\mathbf{W}}} \big\lVert \mathbf{X}_{\text{cal}}\mathbf{W}^{\top}
- \mathbf{X}_{\text{cal}}\hat{\mathbf{W}}^{\top}\big\rVert_F^2 .
$$

Osserviamo che il problema si separa per righe di $\mathbf{W}$ (una per unità
d’uscita), e che tutte le righe hanno la stessa matrice del secondo ordine
$\mathbf{H} = 2\mathbf{X}_{\text{cal}}^{\top}\mathbf{X}_{\text{cal}}$. Il metodo
quantizza una colonna alla volta, nello stesso ordine per tutte le righe. Dopo
ogni colonna $j$ corregge i pesi non ancora quantizzati, indicati con $F$, con
l’aggiornamento di *Optimal Brain Surgeon*,

$$
\boldsymbol{\delta}_F = -\frac{w_j - \mathrm{quant}(w_j)}{[\mathbf{H}_F^{-1}]_{jj}}\,(\mathbf{H}_F^{-1})_{:,j},
$$

che modifica il resto della riga in modo da compensare, al secondo ordine,
l’errore appena commesso sull’uscita. A rendere praticabile il metodo è
l’ordine fisso: $\mathbf{H}_F^{-1}$ è infatti la stessa per tutte le righe, e
si aggiorna una volta per colonna invece che una volta per peso.

**AWQ** {cite}`lin2024awq` parte da un’osservazione complementare: i pesi non
hanno tutti la stessa importanza, e quelli che moltiplicano le attivazioni
grandi vanno protetti, riscalando i canali prima dell’arrotondamento. In tutti
e due i metodi i pesi si arrotondano con la stessa formula usata per la tabella
dei bit. La differenza è che si considera l’effetto di ciascun peso sull’uscita,
e non soltanto il suo valore.

`````

## Otto bit in virgola mobile

Finora l’arrotondamento ha usato livelli equidistanti: il passo è uno solo,
uguale per i numeri piccoli e per quelli grandi, e i livelli si contano con
numeri interi (è il formato `int8`). Con gli stessi otto bit si può scrivere un
numero in virgola mobile, come il `float32` e il `bfloat16` di
{doc}`Prestazioni e scala </PyTorch/prestazioni>`, ma molto più corto. Le GPU
con i tensor core adatti eseguono direttamente i calcoli in questo formato, che
prende il nome di **FP8**: la {doc}`sezione su GEMM e tensor core
</GPU/gemm-e-tensor-core>` lo nomina fra i formati con cui i tensor core
raggiungono il loro picco.

`````{tab} Elementare

Un nastro elastico per misurare ha 255 tacche, sempre le stesse, e prima di
cominciare lo si tende fino all’oggetto più lungo del mucchio. Se nel mucchio
ci sono solo bottoni, le tacche sono vicine fra loro e i bottoni si
misurano bene. Basta però un tavolo nel mucchio perché fra una tacca e la
successiva ci sia mezzo centimetro, anche quando si misurano i bottoni. È il
modo di arrotondare usato finora: il passo è uno solo per tutto il gruppo, e a
deciderlo è l’oggetto più grande.

Quando dicono una misura, le persone fanno diversamente: usano sempre poche
cifre e spostano la virgola. Si dice tre centimetri e mezzo, un metro e
settanta, quattro chilometri e mezzo. In questo modo l’errore è sempre una
piccola parte della misura, qualunque sia la misura e qualunque cosa ci sia
accanto nel mucchio. Il passo, cioè, cresce insieme al numero: è piccolo per le
cose piccole e grande per le grandi.

Gli otto bit si possono usare allo stesso modo: uno per il segno, quattro per
indicare dove va la virgola e tre per le cifre. Con tre bit di cifre, fra una
potenza di due e la successiva ci sono otto gradini. L’errore più grande è
mezzo gradino, quindi su un numero l’errore non supera mai un sedicesimo del
numero stesso, poco più del 6%; in media è molto più piccolo, attorno al 2,6%.

Chi ha bisogno di un intervallo di numeri più ampio sposta un bit dalle cifre
alla virgola: l’intervallo si allarga, ma l’errore arriva fino a un ottavo del
numero, il 12,5%.

La versione con un bit in più per la virgola si usa di solito per le
correzioni calcolate dalla rete mentre impara, che variano di moltissimi ordini
di grandezza. Quella con tre bit di cifre serve per i pesi e per i numeri che
passano da uno strato all’altro, anche durante l’addestramento.

Anche la virgola ha un limite, perché con quattro bit si sposta solo di un
certo numero di posti. Un numero può andare da un sessantaquattresimo
dell’unità a 448 volte l’unità, e questi due limiti sono fissati una volta per
tutte dal formato. Per tutto il gruppo si sceglie allora l’unità di misura,
millimetri o chilometri, in modo che il numero più grande non superi 448:
questa unità è il **fattore di scala**. Finché il numero più piccolo non scende
sotto il sessantaquattresimo, ogni numero conserva il suo errore piccolo.

Se nel mucchio ci sono solo bottoni è più preciso il nastro, perché le sue
tacche vicine danno un errore più piccolo delle tre cifre fisse. Con un tavolo
nel mucchio, invece, è più precisa la virgola. C’è poi una terza possibilità,
già incontrata: tanti nastri corti, uno ogni sessantaquattro oggetti, così che
il tavolo allarghi le tacche soltanto nel suo gruppo.

`````

`````{tab} Superiore

Nel campo normale un numero in virgola mobile a otto bit vale $v = \pm\,
2^{\,k - \beta}\,(1 + m/2^{M})$, dove il segno occupa il primo bit, $k$ è
l’esponente su $E$ bit, $\beta$ lo scostamento (*bias*) e $m$ la mantissa su
$M$ bit. I due formati proposti da Micikevicius e colleghi
{cite}`micikevicius2022fp8` sono E4M3 ($E = 4$, $M = 3$, $\beta = 7$) ed E5M2
($E = 5$, $M = 2$, $\beta = 15$). E4M3 rinuncia agli infiniti e riserva al NaN
la sola configurazione con esponente e mantissa tutti a uno (una per segno). In
questo modo il suo massimo sale da 240 a $1{,}75 \cdot 2^8 = 448$; il minimo
normale è $2^{-6}$, e i subnormali arrivano fino a $2^{-9}$. E5M2 segue le
convenzioni IEEE: arriva a $1{,}75 \cdot 2^{15} = 57\,344$, con minimo normale
$2^{-14}$.

Nel campo normale l’errore relativo dell’arrotondamento al più vicino è
limitato da $2^{-(M+1)}$, il 6,25% per E4M3 e il 12,5% per E5M2,
indipendentemente dalla grandezza del numero. Il suo valore quadratico medio,
con una mantissa distribuita in modo log-uniforme, è circa $0{,}21 \cdot
2^{-M}$, cioè il 2,6% per E4M3 e il 5,3% per E5M2.

Nella quantizzazione intera simmetrica, invece, è limitato l’errore assoluto:
non supera $s/2$, con $s = \max|w|/127$. L’errore relativo sale fino al 100%
sui valori piccoli, perché tutti i valori sotto $s/2$ si arrotondano a zero. Il
valore quadratico medio dell’errore, diviso per la deviazione standard dei
pesi, è $s/(\sqrt{12}\,\sigma_w)$, cioè
$(\max|w|/\sigma_w)/(127\sqrt{12}) \approx (\max|w|/\sigma_w)/440$. Ne segue
che l’intero con una scala per tensore è più preciso dell’E4M3 finché questo
valore resta sotto il 2,6%, cioè finché il massimo resta sotto una dozzina di
deviazioni standard, $\max|w|/\sigma_w \lesssim 11{,}5$.

Micikevicius e colleghi raccomandano E4M3 per i pesi e le attivazioni, che
richiedono precisione, ed E5M2 per i gradienti, che richiedono un intervallo
ampio. L’intervallo di un FP8 resta comunque stretto rispetto a quello di un
`bfloat16`. Per questo, in pratica, il formato si accompagna sempre a un
fattore di scala, calcolato per tensore o per blocco: $\hat{w} =
s\,\mathrm{fp8}(w/s)$, con $s = \max|w| / 448$ per E4M3. Qui
$\mathrm{fp8}(\cdot)$ indica l’arrotondamento al valore rappresentabile più
vicino, che in PyTorch, per E4M3, satura a $\pm 448$.

La proprietà del formato, cioè l’errore relativo limitato, vale finché il
rapporto fra il valore più grande e il più piccolo del gruppo rientra
nell’intervallo rappresentabile. Oltre questo limite i valori piccoli finiscono
fra i subnormali o a zero. Per questa ragione l’addestramento di DeepSeek-V3
usa una scala per ogni tessera di $1 \times 128$ elementi sulle attivazioni e
per ogni blocco di $128 \times 128$ sui pesi; con queste scale adotta E4M3 su
tutti i tensori, gradienti compresi {cite}`liu2024deepseekv3`.

Il vantaggio pratico dell’FP8 dipende dall’hardware. Sui tensor core che lo
supportano, un prodotto fra matrici in FP8 ha un picco doppio rispetto a quello
a 16 bit, e l’accumulo è dichiarato in precisione più alta. Sulle H800,
tuttavia, gli autori di DeepSeek-V3 misurano che l’accumulo nel tensor core
conserva circa 14 bit, e per questo trasferiscono le somme parziali in FP32
ogni 128 elementi.

`````

I due formati FP8 prendono il nome dal modo in cui ripartiscono i bit fra
l’esponente, che indica la posizione della virgola, e la mantissa, che contiene
le cifre. E4M3 assegna quattro bit all’esponente e tre alla mantissa; E5M2 ne
assegna cinque e due.

Il confronto fra intero e virgola mobile usa la matrice `W` e gli ingressi `x`
della prima misura. La matrice compare in due versioni: così com’è, e con un
peso su cento moltiplicato per venti. Per ciascuna versione si misurano il
rapporto fra il peso più grande e la deviazione standard, e l’errore
sull’uscita. L’errore è calcolato con l’intero a una scala sola, con l’intero a
una scala ogni 64 pesi e con i due formati FP8 a una scala sola.

```python
def in_fp8(w, formato):
    s = w.abs().max() / torch.finfo(formato).max  # la scala porta il massimo al tetto
    return (w / s).to(formato).to(torch.float32) * s

caso = torch.Generator().manual_seed(1)           # un sorteggio a parte, per non
pochi = torch.rand(W.shape, generator=caso) < 0.01  # spostare quelli delle altre pagine
con_grandi = W.clone()
con_grandi[pochi] *= 20                           # un peso su cento, venti volte più grande

print(f"{'pesi':<14}{'max/sigma':>10}{'int8':>8}{'int8/64':>9}{'e4m3':>8}{'e5m2':>8}")
for nome, pesi in (("tutti simili", W), ("pochi grandi", con_grandi)):
    esatto = pesi @ x
    err = lambda q: ((q @ x - esatto).norm() / esatto.norm() * 100).item()
    print(f"{nome:<14}{(pesi.abs().max() / pesi.std()).item():10.1f}"
          f"{err(quantizza(pesi, 8)):7.2f}%{err(quantizza(pesi, 8, 64)):8.2f}%"
          f"{err(in_fp8(pesi, torch.float8_e4m3fn)):7.2f}%"
          f"{err(in_fp8(pesi, torch.float8_e5m2)):7.2f}%")
```

```text
pesi           max/sigma    int8  int8/64    e4m3    e5m2
tutti simili         4.6   1.04%    0.60%   2.66%   5.22%
pochi grandi        34.5   7.83%    1.55%   2.50%   5.25%
```

Sui pesi così come sono è più preciso l’intero, con un errore dell’1,04% contro
il 2,66% dell’E4M3; l’1,04% è lo stesso valore della prima tabella. Con il
massimo a 4,6 deviazioni standard, infatti, il passo comune è piccolo, e dà un
errore minore di quello dei tre bit di mantissa dell’E4M3.

Quando un peso su cento è venti volte più grande, il massimo sale a 34,5
deviazioni standard, sette volte e mezzo il valore di prima. L’errore
dell’intero a una scala sola cresce insieme al massimo, e arriva al 7,83%. Gli
errori dei due formati FP8 restano quasi dove erano (2,50% e 5,25%), perché in
virgola mobile l’errore è una frazione di ciascun numero, e non dipende dagli
altri numeri del gruppo.

L’intero con una scala ogni 64 pesi resta però il più preciso di tutti (1,55%),
perché i pesi grandi allargano il passo soltanto nel proprio gruppo. Anche in
questo caso, quindi, [a decidere è chi condivide il passo, più che il
formato]{.pt-matita}. La virgola mobile è più precisa dell’intero a una scala
sola soltanto quando il peso più grande è molto maggiore di tutti gli altri,
come nella seconda riga della tabella. Il suo vantaggio principale è un altro:
sulle GPU che la supportano, un prodotto in FP8 può essere eseguito fino al
doppio della velocità di uno a sedici bit.

## Arrotondare dopo, o saperlo già durante

Resta un’ultima distinzione, che riguarda il momento in cui si arrotonda: a
modello già addestrato, oppure durante l’addestramento.

`````{tab} Elementare

Quasi tutti i metodi incontrati finora si applicano a un modello già
addestrato: si prende una rete che esiste già, si arrotondano i suoi numeri e
si misura quanto si è perso. È il modo meno costoso, perché richiede pochi
minuti, e per otto bit basta quasi sempre. Fa eccezione l’FP8, che si usa anche
mentre la rete impara.

L’altro modo consiste nel far sapere alla rete, mentre impara, che alla fine i
suoi pesi verranno arrotondati. Somiglia a un negozio che sa già che la cassa
accetta soltanto i mezzi euro, e sceglie i prezzi di conseguenza invece di
lasciarli a due e novantasette. La rete conserva da una parte i numeri precisi,
ma esegue i calcoli con quelli arrotondati. In questo modo si accorge di quando
un peso è in bilico fra due gradini, e lo sposta dove l’arrotondamento produce
meno danno.

Questo modo richiede però un altro addestramento: intero, o almeno un lungo
ripasso della rete già addestrata. Per questo lo si usa solo quando i bit sono
pochi, e arrotondare la rete dopo l’addestramento non dà più risultati
accettabili.

C’è poi una difficoltà: l’arrotondamento è un’operazione a gradini, e una
funzione a gradini è piatta ovunque, tranne che nei punti in cui salta da un
gradino al successivo. Una rete impara seguendo la pendenza: sul piano di un
gradino non c’è nessuna pendenza da seguire, e il segnale d’apprendimento si
annullerebbe subito.

Il rimedio è una finzione: nei calcoli in avanti si usano i valori arrotondati,
mentre in quelli all’indietro, con cui la rete calcola le correzioni, si
procede come se l’arrotondamento non ci fosse. Fanno eccezione i numeri
rimasti oltre l’ultimo gradino, ai quali il segnale non arriva affatto. Il
procedimento non è rigoroso dal punto di vista matematico ma, se la finzione è
scelta bene, funziona.

`````

`````{tab} Superiore

Si distingue fra la **quantizzazione post-addestramento** (*post-training
quantization*, PTQ) e l’**addestramento consapevole della quantizzazione**
(*quantization-aware training*, QAT). La prima opera su pesi già fissati, e al
più calibra le scale su un piccolo insieme di dati. Il secondo inserisce
l’operazione di quantizzazione nel grafo in avanti durante l’ottimizzazione
{cite}`jacob2018quantization`. In questo caso i pesi in virgola mobile restano
come «pesi ombra» e si aggiornano normalmente; il passaggio in avanti usa la
loro versione quantizzata.

La difficoltà tecnica è che $\mathrm{round}(\cdot)$ ha derivata nulla quasi
ovunque, e non definita nei punti di salto: il gradiente rispetto ai pesi ombra
sarebbe quindi zero. La soluzione standard è lo **stimatore diretto**
(*straight-through estimator*) {cite}`bengio2013estimating`: nel passaggio
all’indietro si sostituisce la derivata dell’arrotondamento con l’identità,
tipicamente troncata fuori dall’intervallo rappresentabile,

$$
\frac{\partial \hat{w}}{\partial w} \approx
\begin{cases}
1 & \text{se } w \text{ è nell’intervallo rappresentabile},\\
0 & \text{altrimenti}.
\end{cases}
$$

Il gradiente così ottenuto è sbagliato per costruzione, e a lungo la sua
giustificazione è stata solo empirica. Per l’arrotondamento delle
attivazioni, su una classe semplice di reti, esiste però una dimostrazione. Il
risultato riguarda una rete a due strati lineari con attivazione ReLU
binarizzata e ingressi gaussiani. Se lo stimatore è scelto bene, il gradiente
che produce (il *coarse gradient*) è in media correlato positivamente con il
gradiente della perdita di popolazione, il suo opposto è una direzione di
discesa e l’algoritmo converge a un punto critico. Uno stimatore scelto male,
al contrario, rende l’addestramento instabile vicino a certi minimi locali
{cite}`yin2019understanding`.

Il costo di QAT è un ulteriore addestramento, completo oppure di rifinitura di
una rete già addestrata. La regola pratica è quindi questa: si applica PTQ, si
misura il risultato, e si passa a QAT solo quando la misura mostra che PTQ
non basta.

`````

Considerati insieme, questi risultati mostrano che il numero di bit stabilisce
l’ordine di grandezza dell’errore: ogni bit in meno lo raddoppia circa, e da
otto a quattro bit lo moltiplica per diciotto.

A parità di bit, però, il modo in cui si sceglie il passo, e si decide chi lo
condivide, modifica l’errore quanto parecchi bit. Una scala ogni sessantaquattro
pesi porta l’errore dal 18,7% al 10,8%, e un tetto scelto bene lo porta
all’11,4%. Togliere dal gruppo tre componenti su cinquecentododici lo porta dal
7,28% allo 0,20%, quanto cinque bit in più. Sempre con otto bit, infine,
scrivere ciascun numero con la propria virgola lo porta dal 7,83% al 2,50%,
quando qualche peso è molto più grande degli altri.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Arrotondare i pesi funziona per due ragioni: l’errore su ciascun numero è al
  massimo metà del passo, e in una somma di tanti numeri gli errori, alcuni in
  su e altri in giù, in parte si compensano. Una rete, del resto, somma sempre
  tanti numeri insieme.
- Ogni bit in meno raddoppia circa l’errore. A parità di bit, però, conta
  moltissimo il passo, che di solito è deciso dal numero più grande del gruppo
  che lo condivide. Una scala ogni sessantaquattro pesi divide l’errore per un
  fattore 1,74 rispetto a una scala sola per tutta la matrice, a otto bit come
  a tre. A quattro bit, portare sull’ultimo gradino i pochi pesi più grandi dà
  quasi lo stesso risultato.
- A otto bit l’uscita di uno strato cambia di circa l’uno per cento; a quattro
  bit, con una scala sola, di quasi il venti per cento. Quanta accuratezza si
  perda lo dice soltanto la prova sul modello. Chi afferma che i modelli girano
  a quattro bit si riferisce a metodi che fanno più che arrotondare con una
  scala sola.
- Nei modelli linguistici grandi poche componenti delle attivazioni valgono
  molte volte le altre, e allargano il passo per tutte. Se si conservano senza
  arrotondarle tre componenti su cinquecentododici, l’errore scende dal 7,28%
  allo 0,20%.
- Con otto bit si può anche scrivere un numero con la virgola: poche cifre
  fisse e una virgola che si sposta, come quando si dice una misura. L’errore
  non supera mai un sedicesimo del numero, purché il numero sia compreso fra un
  sessantaquattresimo e 448 volte l’unità scelta. Quando i pesi sono tutti
  simili è più preciso l’intero. Quando pochi pesi sono molto più grandi degli
  altri, la virgola è più precisa dell’intero a scala sola. Una scala ogni
  sessantaquattro pesi è più precisa di tutti e due.
- Si può arrotondare un modello già addestrato: costa poco, e per otto bit
  basta quasi sempre. Oppure si può far sapere alla rete, mentre impara, che i
  pesi verranno arrotondati: così i pesi si spostano dove l’arrotondamento
  produce meno danno, ma serve un altro addestramento, intero o almeno un lungo
  ripasso.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Quantizzazione simmetrica a $b$ bit: $\hat{w} = s\,\mathrm{round}(w/s)$ con
  $s = \max|w| / (2^{b-1}-1)$. L’errore per elemento è limitato da $s/2$ e,
  finché il passo non supera un paio di deviazioni standard dei pesi, è
  uniforme con varianza $s^2/12$. Sull’uscita di un prodotto scalare gli errori
  indipendenti crescono come $\sqrt{n}$. Perché l’errore relativo non si
  accumuli occorre inoltre che il segnale cresca allo stesso modo: è un’ipotesi
  sugli ingressi, non sugli arrotondamenti.
- La scelta della scala è l’intervento meno costoso, e agisce in due modi: con
  la granularità (per tensore, per riga, per gruppo di $g$ elementi) e con il
  tetto da cui la si calcola, che a pochi bit conviene fissare sotto il massimo
  {cite}`banner2019post`. Sul prodotto $256 \times 512$ per $512 \times 64$, a
  quattro bit, l’errore è 18,71% con una scala unica calcolata dal massimo,
  11,42% con il tetto ottimo e 10,77% con una scala ogni 64 pesi.
- Le caratteristiche anomale dei Transformer {cite}`dettmers2022llmint8`
  determinano la scala e comprimono tutti gli altri valori. La decomposizione a
  precisione mista le esclude dall’arrotondamento (7,28% contro 0,20%, a otto
  bit, sulle attivazioni della prova). SmoothQuant {cite}`xiao2023smoothquant`
  le sposta nei pesi riscalando i canali, e una rotazione ortogonale le
  ridistribuisce: in tutti e due i casi il prodotto non cambia.
- L’FP8 {cite}`micikevicius2022fp8` (E4M3, massimo 448; E5M2, massimo
  $57\,344$) limita nel campo normale l’errore relativo, che non supera
  $2^{-(M+1)}$ con $M$ bit di mantissa, mentre l’`int8` limita quello assoluto.
  Con una scala unica l’`int8` è più preciso finché
  $\max|w|/\sigma_w \lesssim 11{,}5$ (sui pesi della prova 1,04% contro 2,66%),
  ed è meno preciso con pochi valori anomali grandi (7,83% contro 2,50%); una
  scala ogni 64 pesi lo rende di nuovo il più preciso (1,55%). L’FP8 richiede
  una scala per tensore o per blocco, e il suo vantaggio è il picco doppio dei
  tensor core che lo eseguono.
- Sotto gli otto bit servono metodi che non trattino l’arrotondamento come
  un’operazione locale: GPTQ {cite}`frantar2023gptq` compensa sull’uscita
  l’errore già commesso, mentre AWQ {cite}`lin2024awq` protegge i canali che
  moltiplicano le attivazioni grandi.
- PTQ e QAT: QAT inserisce la quantizzazione nel passaggio in avanti durante
  l’addestramento, e aggira la derivata nulla di $\mathrm{round}$ con lo
  stimatore diretto {cite}`bengio2013estimating`. Lo stimatore è un gradiente
  deliberatamente sbagliato che, se scelto bene, ha garanzie di convergenza su
  reti semplici con attivazioni quantizzate {cite}`yin2019understanding`.
```

`````

La quantizzazione lascia intatta l’architettura della rete: i collegamenti e la
forma restano gli stessi, e cambia solo il numero di bit con cui si scrivono i
pesi e le attivazioni. La potatura, la leva successiva, agisce invece sui
collegamenti: ne elimina una parte e lascia gli altri dove sono.
